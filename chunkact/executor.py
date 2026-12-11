#!/usr/bin/env python3
"""Action chunks for Harness VLA on LIBERO.

Knowledge sources (the memory that is compiled into this file):
  the three operating guides of Harness VLA (cited as SG / PG / EC) and its global memory cards: table SOURCES below;
  the task-family memory cards: chunkact/family.py, where each value cites its cards.

Triggering:
  ONE planner call `approach(pixels | prompt)` (or `approach()` for an instruction without an object to point at) runs
  the whole covered part of the instruction:
       fixture pre-steps (open the drawer the object goes into)  ->  pick_and_place of the pointed object  ->
       following fixture steps (close it / turn on the stove)   ->  next object located BY NAME -> its pick_and_place ...
  and stops where a precondition fails (object not under the gripper after the approach, next object not found by
  name, placement not covered, grasp failed twice ...) with a typed exit that says what the planner should do next.
  When the environment reports `terminated` inside a chunk, the chunk returns at once with exit `terminated` and the
  planner wrapper (chunkact/planner.py) records the finish without another planner turn.
  The planner-facing entry points are `approach` and `verify_and_finish`.  A `wrong_object_under_gripper` hand-off is
  confirmed by calling approach again with pixels on the same spot (within 2 cm), which skips the wrist check.

Chunks (all executed on the tool server, no LLM request):
  pick_and_place   in / on / "right of"   bowl, box, can, tall bottle/carton, mug, moka pot, book  ->  plate, basket, stove,
                   cabinet top, drawer interior, bowl, rack (held contact), caddy pocket, beside a plate
  open_drawer      top (contact skill) / middle, bottom (pitched low pre-pose + spatial pull prompt)
  close_drawer     learned close skill, else closed-gripper push of the front face toward the cabinet body
  turn_stove       contact skill from the home pose, else near the knob
  push_front       rim-grasp the plate and carry it closed to the knob side of the stove
  microwave        side insertion of a held mug through the open door, then a sweep of the hinged door
  not covered      anything the instruction parser cannot read.
Log: <output_dir>/chunkact_log.jsonl, one line per chunk call.
"""
from __future__ import annotations
import re

import json, os, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RPENT_ROOT = ROOT / os.environ.get("CHUNKACT_RPENT_DIR", "rpent")     # the RPent (Harness VLA) checkout, relative to the repository root
sys.path.insert(0, str(RPENT_ROOT)); sys.path.insert(0, str(Path(__file__).resolve().parent))
from robots.libero import toolkit as libero_toolkit  # noqa: E402
from rpent.tools.toolkit import _is_readonly, readonly  # noqa: E402
import perception as P  # noqa: E402
import language as L  # noqa: E402
import family as F  # noqa: E402
# ---- switches (environment variables; the defaults are the released configuration) -------------------------------------
MEMORY_FREE = os.environ.get("CHUNKACT_MEMORY", "0") == "none"   # memory-free test time: the notes returned to the planner carry facts only, no memory-derived advice
PUSH_DERIVE = os.environ.get("CHUNKACT_PUSH_DERIVE", "1") == "1"   # derive "front of the stove" from the stove footprint instead of asking for pixels
PUSH_HELD = os.environ.get("CHUNKACT_PUSH_HELD", "1") == "1"       # aim the held plate's centre (not the gripper) at the derived push target
PLATE_REGRIP = os.environ.get("CHUNKACT_PLATE_REGRIP", "1") == "1"   # a plate held loosely after the lift (wide gap, tilted, creeps out) is set down and re-picked
INSTANCE_RULE = os.environ.get("CHUNKACT_INSTANCE_RULE", "1") == "1"   # "the X next to / between Y": the instance of X nearest Y, even when the planner pointed at another one
RELOCATE = os.environ.get("CHUNKACT_RELOCATE", "1") == "1"   # an object standing in a drawer's travel path is moved aside before the drawer is opened
TABLE_GUARD = os.environ.get("CHUNKACT_TABLE_GUARD", "1") == "1"   # reject planner pixels that lie on the table instead of an object
HEIGHT_GUARD = os.environ.get("CHUNKACT_HEIGHT_GUARD", "1") == "1"   # reject planner pixels for a small table object that back-project onto a fixture high above the table
ELEVATED_WORDS = ("drawer", "stove", "cabinet", "rack", "shelf", "top of", "microwave", "caddy", "basket", "tray", " on ", " in ", "inside")   # "bowl on the cookie box" sits 8+ cm up: any stacked / contained subject is exempt
PLATE_DISC = os.environ.get("CHUNKACT_PLATE_DISC", "1") == "1"   # complete a plate cut by the image border before taking its centre
BOX_CLIP = os.environ.get("CHUNKACT_BOX_CLIP", "1") == "1"       # cap the held-offset estimate of a pinched box over a bowl / plate
CUP_CENTRE = os.environ.get("CHUNKACT_CUP_CENTRE", "1") == "1"   # wrist-view re-centring of a held cup over its receptacle

# ---- knowledge table: the guide passage or global memory card each rule of the chunks comes from --------------------
SOURCES = {
    "frame":        "EC 'Practical rules' 1 / PG 3.1: eef home z ~0.26 OBJECT, ~0.68 LIVING_ROOM, ~1.17 KITCHEN; table top 0.0 / 0.43 / 0.90",
    "refine_shift": "SG protocol step 3: accept the wrist correction only within 3-5 cm of the agentview anchor (max 0.05)",
    "held":         "SG Rule 1b (gap ~0.01-0.05 = holding, ~0.0 = air) + [can-pick-visual-confirmation], [pi0-pick-carries-past-lift-judge-by-grip]: judge by gap + lift, not the success flag; "
                    "[moka-pot-grasp-the-handle-not-the-body]: ~0.078 = open, no grip -> held iff the fingers are not fully shut (gap > 0.002) and gap < 0.07",
    "delivered":    "[pi0-pick-may-place-at-trained-left]: Pi0 may carry the object to its trained place - check where it went, do not re-pick blindly",
    "firm":         "SG recipe step 6: set_gripper(+1, steps=N)",
    "split":        "SG Key hyperparameters: single step within 0.30 m of the eef, split long traversals into carry-z waypoints (0.25)",
    "offset":       "SG bowl eef offset 4.5 cm + [remeasure-loaded-offset-before-descent]: measure body-minus-eef per pick, eef = destination - offset",
    "recv_check":   "SG Common failure modes + PG 3.1 + EC kitchen table (cabinet top ~1.12, drawer interior ~1.09): a point at table height cannot be a cabinet top / rack",
    "descend":      "[closed-gripper-container-insertion], [drawer-top-contact-before-release], [probe-container-floor-by-stall-height]: descend with the gripper closed until the servo stalls on contact; check terminated before opening",
    "no_descend":   "SG Key hyperparameters: TALL BOTTLES carry at z=0.30, release without descending (OBJECT frame)",
    "release":      "SG recipe step 10: release(max_steps=20)",
    "retreat_up":   "[open-retreat-settles-container], [predicate-fires-after-gripper-retreat]: open-gripper vertical retreat 5-8 cm (0.065)",
    "retreat_side": "[retreat-high-before-lateral-near-lined-basket] straight up to carry z first; [predicate-gated-by-eef-proximity-retreat-clear] then laterally clear (0.10)",
    "settle":       "[low-contact-seat-after-release], [near-target-repick], [near-miss-corrective-pick]: object upright near the target, predicate silent: short pi0_pick from a low pose",
    "second_item":  "[basket-two-cans-wedge-not-stack], [boxes-tolerate-stacking-in-basket]: second object beside the first, toward a closed wall",
    "front_zone":   "[knob-side-front-zone]: 'front of the stove' = the knob / control side",
    "order":        "[place-order-never-carry-over-placed-object]; [10_swap_t2] grasp the pot before the knob (a knob contact tilts the wrist)",
    "finish":       "[predicate-fires-after-gripper-retreat], [open-retreat-settles-container], [predicate-gated-by-eef-proximity-retreat-clear] + "
                    "SG recipe step 11 (verify terminated, then finish): the LAST chunk of every episode - an open-gripper retreat up (0.065) "
                    "and clear (0.10) re-checks the predicate; terminated -> the finish is recorded, nothing else is written",
}
FRAMES = {   # the three scene types, told apart by the table height (EC guide); heights in metres
    "OBJECT":  {"table": 0.0,  "floor": None, "zmax": None},
    "LIVING":  {"table": 0.43, "floor": 0.44, "zmax": 1.15},
    "KITCHEN": {"table": 0.90, "floor": 0.91, "zmax": 1.30},
}
REFINE_MAX_SHIFT = 0.05             # largest accepted wrist-camera correction of the target (SOURCES['refine_shift'])
HOLD_LO, HOLD_HI = 0.002, 0.07      # gripper width range that counts as holding an object (SOURCES['held'])
PICK_KINDS = ("place", "beside", "push")    # sub-goals that move an object (the ones `pixels` / `prompt` can name)
NO_PLACE = ()                       # the microwave is covered (side insertion + hinged door)
ELEVATED_RECV = ("cabinet", "rack")   # receptacles that stand above the table: a point at table height cannot be one
ELEVATED_PICK = ("drawer", "stove", "cabinet")      # order matters: "in the top drawer of the cabinet" is a drawer pick


def frame_of(z0):
    """scene type from the end-effector home height z0."""
    return "OBJECT" if z0 < 0.47 else ("LIVING" if z0 < 0.925 else "KITCHEN")


WORKSPACE_XY = 0.50                     # |x|, |y| of any target / receptacle point (table span is about +-0.4 m)


def off_workspace(xyz, fr):
    """True when a back-projected point cannot be on the table: outside the xy workspace, below the table top or far above it
    (planner pixels that hit the wall / floor / robot base)."""
    return (abs(xyz[0]) > WORKSPACE_XY or abs(xyz[1]) > WORKSPACE_XY or xyz[2] < fr["table"] - 0.05 or xyz[2] > fr["table"] + 0.55)


def width(state):
    """gripper opening (metres) from the two finger joint positions."""
    q = (state or {}).get("robot0_gripper_qpos") or [0, 0]
    return float(q[0] - q[1])


def _primitive_result(res):
    """the result dict of a primitive, whether the tool returned it directly or wrapped in its log."""
    return res if "success" in res else ((res.get("log") or {}).get("result") or {})


def _round4(v):
    """a vector rounded to 4 decimals (for the logs)."""
    return [round(float(x), 4) for x in v]


class Runtime:
    """State kept across the chunk calls of one episode, and the plumbing to run a registered primitive inside a chunk:
    the environment state is captured after every primitive, exactly as when the planner calls it."""

    def __init__(self, tk):
        self.tk, self.orig = tk, {}
        self.done, self.placed = [], []          # finished goal indices; placed objects [{goal, xyz, recv}]
        self.log_path = Path(tk._state_output_dir) / "chunkact_log.jsonl"
        self.calls = 0

    def log(self, rec):
        """append one record to the chunk log."""
        with open(self.log_path, "a") as f:
            f.write(json.dumps({"t": time.time(), **rec}, default=str) + "\n")

    def call(self, name, **args):
        """run the primitive `name`; -> (result, captured env state or None for a read-only tool)."""
        _, h = self.tk._tools[name]
        h = self.orig.get(name, h)
        t0 = time.perf_counter()
        try:
            res = h(**args)
        except Exception as e:
            res = {"error": str(e)}
        res = res if isinstance(res, dict) else {"value": res}
        if _is_readonly(h):
            return res, None
        cap = self.tk.get_env_state(command={"action": name, **args}, result=res, elapsed_s=round(time.perf_counter() - t0, 2))
        rec = self.tk._state.latest_record()
        if rec is not None:
            self.tk._publish_step(rec)
        return res, cap

    def lang(self):
        """the task instruction: the planner-supplied plain form when given, else the environment's task language."""
        if getattr(self, "lang_override", None):
            return self.lang_override
        try:
            return self.tk.state.get(0).extras.get("task_language") or ""
        except Exception:
            return ""

    def world_points(self):
        """the latest agentview point cloud in world coordinates, N x 3."""
        rec = self.tk._state.latest_record()
        pts = np.asarray(self.tk.state.load("agentview_world_high.npz", step=rec.step_idx), dtype=float).reshape(-1, 3)
        return pts[np.isfinite(pts).all(1)]

    def centroid_near(self, xy, r, zlo, zhi, min_n=300):
        """centroid of the points within r of xy and between heights zlo and zhi, or None."""
        try:
            return P.centroid_near(self.world_points(), xy, r, zlo, zhi, min_n)
        except Exception:
            return None

    def open_side(self, xyz):
        """direction from xyz toward the side with free space around it, or None."""
        try:
            return P.open_side(self.world_points(), xyz)
        except Exception:
            return None

    def pick_goal(self, goals, hint=None, kinds=("place", "beside", "push")):
        """index of the remaining sub-goal (of the given kinds) the hint names; without a usable hint the first remaining one."""
        rem = [i for i in range(len(goals)) if i not in self.done and goals[i]["kind"] in kinds and goals[i]["chunk"]]
        dn = [i for i in self.done if i < len(goals) and goals[i]["kind"] in kinds and goals[i]["chunk"]]
        redo = False
        if not rem:                                     # every covered goal was executed but the task is not over: the planner
            rem = dn; redo = bool(rem)                  # re-approaches -> redo one
        if not rem:
            return None
        hw = L.words(hint) if hint else set()
        if hw and not redo and dn:                      # the hint names an already-done object better than any remaining one -> redo it
            sc_ = lambda i: (len(hw & L.words(L.short_phrase(goals[i]["subject"]))) / max(1, len(hw | L.words(L.short_phrase(goals[i]["subject"])))))
            bd, br = max(dn, key=sc_), max(rem, key=sc_)
            if sc_(bd) >= 0.5 and sc_(bd) > sc_(br):
                rem = [bd]; redo = True
        best, bs = None, 0.0
        for i in rem:
            sw = L.words(L.short_phrase(goals[i]["subject"]))
            if not sw or not hw:
                continue
            sc = len(hw & sw) / len(hw | sw)
            if sc > bs:
                best, bs = i, sc
        gi = best if (best is not None and bs >= 0.34) else rem[-1 if redo else 0]
        if redo:                                        # unlock: it is no longer "done", and its placement record is dropped
            self.done = [i for i in self.done if i != gi]; self.placed = [p for p in self.placed if p.get("goal") != gi]
            self.redo = getattr(self, "redo", []) + [gi]
        return gi


APPROACH_SPEC = {
    "name": "approach",
    "description": (
        "Run the scripted part of the task instruction from where it stands. Give the object the instruction says to pick "
        "EITHER by `pixels` (1-5 [row, col] pixels on it in the 1024x1024 agentview image, same convention as back_project) OR "
        "by `prompt` (a plain visual phrase such as 'the white plate'; never a brand or label name - for cans, boxes, bottles "
        "and cartons give pixels). When the instruction moves MORE THAN ONE object give BOTH: `pixels` on the object you chose "
        "and `prompt` = its name exactly as the instruction writes it. For an instruction with nothing to pick (open a drawer, "
        "turn on the stove) call it with no arguments. The tool localises the object, parks the open gripper above it, checks "
        "from the wrist camera that an object is under the gripper, then grasps, carries, lowers, releases and retreats, runs "
        "the fixture steps of the instruction (open / close the drawer, turn on the stove) and continues with the next object "
        "when it can find it by name. It returns ONE merged result: the state and images after the last step and the report "
        "`chunkact` (stages, `exit`, `next`). `exit` = `terminated` -> the task is done: go to the termination step. Any other "
        "exit says where it stopped and what to do (point at the next object with `approach`, or continue with the primitives)."),
    "input_schema": {"type": "object", "properties": {
        "prompt": {"type": "string", "description": "plain visual phrase, or the object's name in the instruction when pixels are given"},
        "pixels": {"type": "array", "items": {"type": "array", "items": {"type": "integer"}, "minItems": 2, "maxItems": 2},
                   "minItems": 1, "maxItems": 5, "description": "1-5 [row, col] agentview pixels on the target"},
        "receptacle_pixels": {"type": "array", "items": {"type": "array", "items": {"type": "integer"}, "minItems": 2, "maxItems": 2},
                              "minItems": 1, "maxItems": 5, "description": "optional: 1-5 agentview pixels on the surface where the object must rest"},
        "instruction": {"type": "string", "description": "optional: when the task language is a paraphrase (polite wording, synonyms, "
                        "descriptions instead of names), the SAME instruction rewritten in plain LIBERO form, e.g. 'put the black bowl on the "
                        "plate' / 'open the top drawer and put the bowl inside' / 'turn on the stove and put the moka pot on it'; the tool parses "
                        "this text into its sub-goals"}},
        "additionalProperties": False}}


FINISH_SPEC = {
    "name": "verify_and_finish",
    "description": (
        "The closing chunk of the episode. Call it when you believe the instruction is complete (after your own primitives "
        "placed / pushed / opened something, or after a chunk stopped and you finished the rest), INSTEAD of writing an audit "
        "file or calling `finish` yourself. It reads the current state, and if the task is not yet terminated it runs the memory's "
        "release-and-retreat rules with the open gripper (6.5 cm up, then 10 cm clear of the last placement) and re-checks the "
        "predicate after every step. Exit `terminated` -> the task is done and the finish is recorded for you. Exit "
        "`not_terminated` -> the predicate is still silent: the note says what the chunk saw (gripper width, height); re-perceive "
        "and continue with `approach` (a remaining object) or the primitives. It never resets."),
    "input_schema": {"type": "object", "properties": {}, "additionalProperties": False}}
if MEMORY_FREE:
    FINISH_SPEC["description"] = FINISH_SPEC["description"].replace("it runs the memory's release-and-retreat rules", "it runs its release-and-retreat sequence")


class Stop(Exception):
    """Raised by any stage to end the chunk call with a typed exit: (exit name, note for the planner)."""

    def __init__(self, exit_, note):
        super().__init__(note); self.exit, self.note = exit_, note


class ChunkExecutor:
    """The chunk executor of one episode: the planner-facing entry points (approach, verify_and_finish), the
    sub-goal sequencing, and one method per chunk (pick_place, open_drawer, close_drawer, turn_stove, push_front, microwave).
    tk = the LIBERO toolkit, rt = the Runtime."""

    def __init__(self, tk, rt):
        self.tk, self.rt, self.target = tk, rt, None
        self.frame, self.home = None, None
        self.last = {"state": None}
        self.stages, self.stage = [], None
        self.recv_pixels = None

    # ---- small helpers -----------------------------------------------------------------------------------------------
    def _frame(self):
        """scene type of this episode (cached); also records the home pose."""
        if self.frame is None:
            r, _ = self.rt.call("view_env_state", step=0)
            self.home = list(r["state"]["robot0_eef_pos"])
            self.frame = frame_of(float(self.home[2]))
        return self.frame

    def _fr(self):
        """the FRAMES entry (table height etc.) of this episode's scene type."""
        return FRAMES[self._frame()]

    def _map(self, step=None, cam="agentview"):
        """per-pixel world coordinates (H x W x 3) of a camera image, latest step by default."""
        rec = self.tk._state.latest_record()
        return np.asarray(self.tk.state.load(f"{cam}_world_high.npz", step=rec.step_idx if step is None else step), dtype=float)

    def _cam_xy(self):
        """agentview camera position (x, y) from the saved camera metadata; LIBERO's front camera when it cannot be read."""
        try:
            rec = self.tk._state.latest_record()
            m = self.tk.state.load("agentview_metadata.json", step=rec.step_idx)
            E = m.get("extrinsic_cam2world"); E = json.loads(E) if isinstance(E, str) else E
            return np.array([float(E[0][3]), float(E[1][3])])
        except Exception:
            return np.array([0.6066, 0.0])

    def _bp(self, pixels):
        """back-project up to 5 agentview [row, col] pixels -> list of world points."""
        pts = []
        for rc in list(pixels)[:5]:
            try:
                r = self.rt.orig["back_project"](row=int(rc[0]), col=int(rc[1]), camera="agentview")
            except Exception as e:
                r = {"error": str(e)}
            if isinstance(r, dict) and isinstance(r.get("world_xyz"), list):
                pts.append(r["world_xyz"])
        return pts

    def _seg(self, prompt=None, point=None, cam="agentview", min_score=0.2):
        """SAM3 segmentation on the latest image by text prompt or by point; -> the result with a world position, or None."""
        try:
            if point is not None:
                r = self.rt.orig["segment"](point=[int(point[0]), int(point[1])], camera=cam, step=-1)
            else:
                r = self.rt.orig["segment"](prompt=str(prompt), camera=cam, step=-1, min_score=min_score)
        except Exception as e:
            return None
        if not isinstance(r, dict) or not isinstance(r.get("world_xyz"), list):
            return None
        return r

    def _footprint(self, r):
        """footprint centre and supporting-surface height of a segmented object (perception.footprint), or None."""
        try:
            return P.footprint(self._map(), r.get("box")) if r and r.get("box") else None
        except Exception:
            return None

    def _cavity(self, r, table):
        """floor inside a drawer mask box: the most populated 1 cm height band between 1 and 30 cm above the table, points within
        1.2 cm of it -> [x, y, z_floor, points, extent_x, extent_y] or None (the table itself and the walls are excluded)."""
        try:
            W = self._map(); H, Wd = W.shape[:2]; x1, y1, x2, y2 = [int(round(float(v))) for v in r["box"]]
            x1, y1, x2, y2 = max(0, x1), max(0, y1), min(Wd - 1, x2), min(H - 1, y2)
            Q = W[y1:y2 + 1, x1:x2 + 1].reshape(-1, 3); Q = Q[np.isfinite(Q).all(1)]
            zz = Q[:, 2]; sel = zz[(zz > table + 0.01) & (zz < table + 0.30)]
            if len(sel) < 300:
                return None
            hist, edges = np.histogram(sel, bins=np.arange(table + 0.01, table + 0.31, 0.01))
            k = int(np.argmax(hist)); zf = float((edges[k] + edges[k + 1]) / 2)
            Fl = Q[np.abs(Q[:, 2] - zf) < 0.012]
            if len(Fl) < 300:
                return None
            ex, ey = float(np.ptp(Fl[:, 0])), float(np.ptp(Fl[:, 1]))
            if not (0.08 < ex < 0.45 and 0.08 < ey < 0.45):
                return None
            c = Fl.mean(0)
            return [float(c[0]), float(c[1]), zf, Fl, ex, ey]
        except Exception:
            return None

    def _drawer_target(self, goal, fr):
        """placement point inside an open drawer: the centroid of the drawer floor visible inside the drawer mask (the visible floor
        IS the pulled-out part; a mode-height band keeps the table and the walls out).  Low mask scores are accepted because the
        floor geometry is checked.  Fallback: 9 cm inward from the drawer's handle along the slide axis [10_swap_t3]."""
        which = L.drawer_which(goal["object"]); info = {"which": which}
        cav = None
        on_top = "top of" in (goal.get("object") or "").lower()
        if on_top:                                                  # "on the top of the drawer" means the cabinet top:
            info["cabinet_top"] = True                              # expect the cabinet-top height instead of a drawer floor
        for nm in (("the top of the cabinet", "the cabinet top") if on_top else ()) + (f"the open {which} drawer", "the open drawer", f"the inside of the {which} drawer", "the inside of the drawer"):
            r = self._seg(prompt=nm, min_score=0.08)
            if r is None:
                continue
            cav = self._cavity(r, fr["table"])
            exp = fr["table"] + (F.DRAWER_OPEN.get("cabinet_top_above_table", 0.225) if on_top else F.DRAWER_OPEN["floor_above_table"].get(which, 0.165))
            if cav is not None and abs(cav[2] - exp) < (0.05 if on_top else F.DRAWER_OPEN["floor_tol"]):        # accept the mask only when its floor is at the height
                info.update(how="name", prompt=nm, score=round(float(r.get("score") or 0), 3)); break   # expected for this drawer level: an "open drawer" prompt
            if cav is not None:                                                            # is sometimes segmented as the cabinet top
                info.setdefault("rejected", []).append({"prompt": nm, "floor_above_table": round(cav[2] - fr["table"], 3), "expected": round(exp - fr["table"], 3)})
            cav = None
        if cav is not None:
            xyz = [cav[0], cav[1], cav[2]]
            info.update(centre_from="visible floor centroid", floor_extent=[round(cav[4], 3), round(cav[5], 3)], height_above_table=round(xyz[2] - fr["table"], 3))
            self._drawer_floor = cav
            return xyz, info
        hd = self._seg(prompt=F.DRAWER_OPEN["handle_prompt"].format(which=which)) or self._seg(prompt=F.DRAWER_OPEN["handles_prompt"])
        body = self._seg(prompt="the cabinet") or self._seg(prompt="the wooden cabinet")
        if hd is not None and body is not None:
            h = list(hd["world_xyz"]); bxy = np.asarray(body["world_xyz"][:2]); ax = bxy - np.asarray(h[:2]); nn = float(np.linalg.norm(ax))
            if nn > 0.05:
                u = ax / nn
                xyz = [h[0] + 0.09 * u[0], h[1] + 0.09 * u[1], fr["table"] + (F.DRAWER_OPEN.get("cabinet_top_above_table", 0.225) if on_top else (0.02 if which == "bottom" else 0.19))]
                info.update(how="handle", centre_from="handle + 0.09 toward the cabinet body", height_above_table=round(xyz[2] - fr["table"], 3))
                self._drawer_floor = None
                return xyz, info
        raise Stop("receptacle_rejected", f"the {which} drawer could not be located (no drawer floor in any mask, no handle + cabinet pair): call approach "
                                          "again with the same pixels AND receptacle_pixels (1-3 pixels on the open drawer's floor)")

    def _open_len(self, which, ax, fr):
        """remaining pulled-out length of a drawer along the push axis from the visible floor (None when no floor mask)."""
        try:
            r_ = self._seg(prompt=f"the open {which} drawer", min_score=0.08) or self._seg(prompt="the open drawer", min_score=0.08)
            if r_ is None:
                return 0.0 if self._seg(prompt="the open drawer", min_score=0.3) is None else None
            cav = self._cavity(r_, fr["table"])
            if cav is None:
                return None
            exp = fr["table"] + F.DRAWER_OPEN["floor_above_table"].get(which, 0.165)
            if abs(cav[2] - exp) > F.DRAWER_OPEN["floor_tol"]:
                return None
            return float(cav[4] if abs(ax[0]) > 0.5 else cav[5])
        except Exception:
            return None

    def _drawer_axis(self, fl, fr):
        """slide axis of an open drawer, pointing INTO the cabinet body: the side of the visible floor with a tall wall beside it
        (same rule as close_drawer).  None when nothing is tall."""
        try:
            Fl = fl[3]; xmin, xmax = float(Fl[:, 0].min()), float(Fl[:, 0].max()); ymin, ymax = float(Fl[:, 1].min()), float(Fl[:, 1].max())
            P_ = self.rt.world_points(); T = P_[(P_[:, 2] > fr["table"] + 0.10) & (P_[:, 2] < fr["table"] + 0.35)]
            sides = {
                (1.0, 0.0):  int(((T[:, 0] > xmax) & (T[:, 0] < xmax + 0.12) & (T[:, 1] > ymin) & (T[:, 1] < ymax)).sum()),
                (-1.0, 0.0): int(((T[:, 0] < xmin) & (T[:, 0] > xmin - 0.12) & (T[:, 1] > ymin) & (T[:, 1] < ymax)).sum()),
                (0.0, 1.0):  int(((T[:, 1] > ymax) & (T[:, 1] < ymax + 0.12) & (T[:, 0] > xmin) & (T[:, 0] < xmax)).sum()),
                (0.0, -1.0): int(((T[:, 1] < ymin) & (T[:, 1] > ymin - 0.12) & (T[:, 0] > xmin) & (T[:, 0] < xmax)).sum()),
            }
            best = max(sides, key=sides.get)
            return np.asarray(best) if sides[best] > 200 else None
        except Exception:
            return None

    def _knob(self):
        """the stove's control knob by name: the first of family.STOVE['knob_prompts'] that SAM3 finds (first at score >= 0.2)
        and that lies at stove height (a moka pot's lid knob is also 'a black knob')."""
        tab = self._fr()["table"]
        for i, p in enumerate(F.STOVE["knob_prompts"]):
            r = self._seg(prompt=p, min_score=0.2 if i == 0 else F.STOVE["knob_min_score"])
            if r is not None and tab - 0.02 < r["world_xyz"][2] < tab + 0.15:
                return r
        return None

    def _top_z(self, xy, r=0.04, n=30):
        """median height of the points within r of xy (None with fewer than n points)."""
        W = self._map(); A = W.reshape(-1, 3); A = A[np.isfinite(A).all(1)]
        d = np.hypot(A[:, 0] - xy[0], A[:, 1] - xy[1]); top = A[d < r]
        return float(np.median(top[:, 2])) if len(top) >= n else None

    def state(self):
        """robot state after the last primitive."""
        return self.last.get("state") or {}

    def eef(self):
        """current end-effector position."""
        return list(self.state().get("robot0_eef_pos") or self.home or [0, 0, 0])

    def terminated(self):
        """True once the environment reported the task as solved."""
        return bool(self.last.get("terminated"))

    def holding(self):
        """True when the gripper width says an object is between the fingers."""
        return HOLD_LO < width(self.state()) < HOLD_HI

    def step(self, name, **args):
        """run one primitive as a step of the current stage, log it, and end the chunk with exit `terminated` when the task is solved."""
        r, c = self.rt.call(name, **args)
        st = (c or {}).get("state") or {}
        if self.stage is not None:
            self.stage["steps"].append({"tool": name, "args": {k: (_round4(v) if isinstance(v, list) else v) for k, v in args.items()
                                                                if k in ("xyz", "prompt", "gripper", "max_chunks", "step_clip", "target_pitch", "target_yaw", "steps")},
                                        "width": round(width(st), 4) if st else None,
                                        "eef_z": round(st["robot0_eef_pos"][2], 4) if st.get("robot0_eef_pos") else None,
                                        "terminated": bool((c or {}).get("terminated"))})
        if c:
            self.last = c
        if self.terminated():
            raise Stop("terminated", f"the task TERMINATED during {name}")
        return r, c

    def move(self, xyz, gripper, **kw):
        """move_to, with a long traversal split into waypoints of at most 0.25 m (SOURCES['split'])."""
        e = self.eef(); dd = float(np.hypot(xyz[0] - e[0], xyz[1] - e[1])); n = max(1, int(dd // 0.25) + 1)
        for i in range(1, n + 1):
            wp = [e[0] + (xyz[0] - e[0]) * i / n, e[1] + (xyz[1] - e[1]) * i / n, xyz[2]]
            self.step("move_to", xyz=wp, gripper=gripper, **kw)

    def begin(self, kind, goal):
        """open a new stage record (one per chunk kind executed) and make it current."""
        self.stage = {"kind": kind, "goal": goal, "frame": self._frame(), "steps": [], "variant": [], "t0": time.time()}
        self.stages.append(self.stage)
        return self.stage

    # ---- planner-facing entry points ------------------------------------------------------------------------------------
    def _set_instruction(self, instruction):
        """planner-supplied canonical instruction: when the planner re-phrases it mid-task and the parsed
        sub-goal list changes, done / placed / redo indices (which refer to the OLD list) are re-mapped by sub-goal text."""
        rt = self.rt
        old_goals = L.all_goals(rt.lang()); rt.lang_override = instruction; new_goals = L.all_goals(rt.lang())
        ot = [self._goal_text(g) for g in old_goals]; nt = [self._goal_text(g) for g in new_goals]
        if ot == nt or not (rt.done or rt.placed or getattr(rt, "redo", [])):
            return None
        idx = {t: i for i, t in enumerate(nt)}
        remap = {i: idx.get(t) for i, t in enumerate(ot)}
        rt.done = [remap[i] for i in rt.done if remap.get(i) is not None]
        rt.placed = [dict(p, goal=remap[p["goal"]]) for p in rt.placed if remap.get(p.get("goal")) is not None]
        rt.redo = [remap[i] for i in getattr(rt, "redo", []) if remap.get(i) is not None]
        self._relabeled = {"from": ot, "to": nt, "done": list(rt.done)}
        return self._relabeled

    def _fixture_continue(self, goals, prompt):
        """True when `pixels` / `prompt` arrive after every placement is done while a fixture sub-goal (knob, drawer) remains and the
        prompt does not name a placed object better than the fixture: continue with the fixture step, never redo the placement."""
        rt = self.rt
        pick_rem = [i for i, g in enumerate(goals) if i not in rt.done and g["chunk"] and g["kind"] in PICK_KINDS]
        fx_rem = [i for i, g in enumerate(goals) if i not in rt.done and g["chunk"] and g["kind"] not in PICK_KINDS]
        if pick_rem or not fx_rem:
            return False
        hw = L.words(prompt) if prompt else set()
        jac = lambda a, b: len(a & b) / max(1, len(a | b))
        dn_sc = max((jac(hw, L.words(L.short_phrase(goals[i]["subject"]))) for i in rt.done if i < len(goals) and goals[i]["kind"] in PICK_KINDS), default=0.0)
        fx_sc = max((jac(hw, L.words((goals[i].get("object") or goals[i].get("subject") or ""))) for i in fx_rem), default=0.0)
        return (not hw) or fx_sc >= dn_sc

    def approach(self, prompt=None, pixels=None, receptacle_pixels=None, instruction=None):
        """planner entry point: run every covered sub-goal from the pointed object on; returns the merged result with a typed exit."""
        rt = self.rt; rt.calls += 1
        if instruction:
            self._set_instruction(instruction)
        self.stages = []; self.stage = None; self.recv_pixels = receptacle_pixels
        r0, _ = rt.call("view_env_state", step=-1)
        self.last = {"state": r0.get("state"), "terminated": bool(r0.get("terminated"))}
        self._frame()
        goals = L.all_goals(rt.lang())
        if not goals:
            return self._out("not_covered", "the instruction could not be parsed into sub-goals: continue with the primitives")
        try:
            if self.terminated():
                raise Stop("terminated", "the task is already terminated")
            if pixels or prompt:
                if self._fixture_continue(goals, prompt):     # every placement is done: pointing now means "help with the fixture step"
                    self._fixture_hint = pixels or None
                    self._run_from(goals, None)
                    raise Stop("done_covered", "every covered sub-goal was executed but the task did not terminate: re-perceive and continue")
                gi = rt.pick_goal(goals, prompt if prompt else None)
                if gi is None:
                    raise Stop("not_covered", "no remaining sub-goal with an object to pick could be parsed: continue with the primitives")
                self._run_pre_steps(goals, gi)
                self._approach_object(goals[gi], gi, prompt, pixels)
                self._run_from(goals, gi)
            else:
                nxt = self._next_goal(goals)
                if nxt is None:
                    raise Stop("done_covered", "every covered sub-goal is done")
                if goals[nxt]["kind"] in ("place", "beside", "push"):
                    raise Stop("need_pixels", f"the next sub-goal moves '{goals[nxt]['subject']}': call approach with pixels on it")
                self._run_from(goals, None)
            raise Stop("done_covered", "every covered sub-goal was executed but the task did not terminate: re-perceive and continue")
        except Stop as s:
            return self._out(s.exit, s.note)

    def verify_and_finish(self):
        """the closing chunk (SOURCES["finish"]): re-check the predicate; if silent, retreat the OPEN gripper up and clear the way the
        memory says the predicate fires, re-checking after every step; report `terminated` or `not_terminated` with what it saw."""
        rt = self.rt; rt.calls += 1
        self.stages = []; self.stage = None
        r0, _ = rt.call("view_env_state", step=-1)
        self.last = {"state": r0.get("state"), "terminated": bool(r0.get("terminated"))}
        frame = self._frame()
        st = self.begin("finish", None)
        try:
            if self.terminated():
                raise Stop("terminated", "the task is already terminated: the finish is recorded")
            e = self.eef(); w = width(self.state())
            st["width"], st["eef_z"] = round(w, 4), round(e[2], 4)
            if self.holding():
                raise Stop("not_terminated", f"the gripper is still closed on something (width {w:.3f}): the instruction is not finished - "
                                             "place it first (approach with pixels on it, or the primitives)")
            st["variant"].append("retreat_up")                                                     # [predicate-fires-after-gripper-retreat]
            self.step("move_to", xyz=[e[0], e[1], e[2] + 0.065], gripper=-1, max_steps=30, step_clip=F.DESCENT_CLIP[frame])
            ref = (rt.placed[-1]["xyz"] if rt.placed else self.home)                                 # clear of the last placement, else toward home
            e2 = self.eef(); d = np.asarray(e2[:2]) - np.asarray(ref[:2]); nn = float(np.linalg.norm(d))
            if nn < 1e-3 or not rt.placed:
                d = np.asarray(self.home[:2]) - np.asarray(e2[:2]); nn = float(np.linalg.norm(d)) or 1.0
            st["variant"].append("retreat_side")                                                   # [predicate-gated-by-eef-proximity-retreat-clear]
            self.step("move_to", xyz=[e2[0] + 0.10 * d[0] / nn, e2[1] + 0.10 * d[1] / nn, e2[2]], gripper=-1, max_steps=40)
            raise Stop("not_terminated", f"gripper not holding anything (width {w:.3f}), retreated 6.5 cm up and 10 cm clear, predicate still silent: the "
                                         "instruction is not complete - look at the returned images, then continue with approach (a remaining "
                                         "object) or the primitives; call verify_and_finish again when done")
        except Stop as s:
            return self._out(s.exit, s.note, chunk="verify_and_finish")

    # ---- structured hand-off: which sub-goal, where to look, what the chunk measured, what "done" looks like ---------
    HANDOFF_EXITS = ("subgoal_unverified", "placed_not_terminated", "grasp_failed", "lost_at_lift", "lost_in_carry", "carry_stalled",
                     "not_terminated", "open_unverified", "delivered_unverified", "done_covered", "wrong_object_under_gripper")
    CHECKS = {   # the check a person would make on the image - per sub-goal kind x receptacle class (SG "verify terminated" step, predicate cards)
        ("place", "stove"):     "the {s} must stand UPRIGHT on the burner plate; a tipped-over {s} or one off the plate does not count as 'on'",
        ("place", "plate"):     "the {s} must rest inside the plate rim, roughly centred (within ~5 cm); on the rim or beside the plate does not count",
        ("place", "bowl"):      "the {s} must sit inside the bowl, below its rim",
        ("place", "basket"):    "the {s} must be inside the basket cavity below the rim; standing against the outside wall or on the rim does not count",
        ("place", "drawer"):    "the {s} must be inside the drawer cavity (below the drawer lip); resting on the drawer front or the cabinet top does not count",
        ("place", "caddy"):     "the {s} must be inside the named caddy compartment, below its rim",
        ("place", "microwave"): "the {s} must be inside the microwave cavity, past the door frame",
        ("place", "cabinet"):   "the {s} must stand upright on the cabinet top surface (not on the drawer front, not on the table)",
        ("place", "rack"):      "the {s} must lie in a rack slot, supported by the rack, not on the table beside it",
        ("beside", None):       "the {s} must be on the same surface within ~10 cm of the {o}, on the side the instruction names",
        ("push", None):         "the {s} centre must be in the zone directly in front of the stove (between the stove and the robot), not at its side",
        ("open", None):         "the {o} front must visibly protrude from the cabinet (handle moved >= 6 cm outward)",
        ("close", None):        "the {o} front must be flush with the cabinet face",
        ("turn_on", None):      "the stove coil must be visibly red",
    }

    def _goal_text(self, g):
        """a sub-goal as a plain sentence."""
        k = g.get("kind"); s_, o = g.get("subject") or "", g.get("object") or ""
        fx = o or s_                                   # fixture goals carry the drawer / stove in whichever slot the parser filled
        if k == "place":   return f"put the {s_} {g.get('predicate') or 'on'} the {o}"
        if k == "beside":  return f"put the {s_} {g.get('predicate') or 'beside'} the {o}"
        if k == "push":    return f"push the {s_} to the front of the {o}"
        if k == "open":    return f"open the {fx}"
        if k == "close":   return f"close the {fx}"
        if k == "turn_on": return f"turn on the {fx}"
        return f"{g.get('predicate')}: {s_} -> {o}"

    def _pixel_of(self, xyz):
        """agentview [row, col] of a world point: nearest valid pixel of the latest world map (the same map back_project uses)."""
        try:
            W = self._map(); m = np.isfinite(W).all(axis=-1)
            d = ((W - np.asarray(xyz, dtype=float)) ** 2).sum(axis=-1); d[~m] = np.inf
            i = int(np.argmin(d)); r, c = divmod(i, W.shape[1])
            return [int(r), int(c)] if np.isfinite(d.flat[i]) and d.flat[i] < 0.05 ** 2 else None
        except Exception:
            return None

    def _handoff_info(self, exit_):
        """the structured hand-off block of a typed exit: current sub-goal, done and remaining ones, where to look in the
        image, what the chunk measured, and the visual check that tells whether the sub-goal holds."""
        rt = self.rt; goals = L.all_goals(rt.lang()); g = (self.stage or {}).get("goal") if self.stage else None
        key = lambda x: ((x or {}).get("kind"), (x or {}).get("subject"), (x or {}).get("object"), (x or {}).get("predicate"))
        idx = next((i for i, x in enumerate(goals) if key(x) == key(g)), None) if g else None
        done = [self._goal_text(goals[i]) for i in rt.done if i < len(goals)]
        remaining = [self._goal_text(x) for i, x in enumerate(goals) if i not in rt.done and i != idx]
        sub = {"index": (idx + 1) if idx is not None else None, "total": len(goals), "text": self._goal_text(g) if g else None,
               "done": done, "remaining": remaining}
        st = self.stage or {}; recv = st.get("receptacle") or {}
        try:
            stt = self.state(); w = round(width(stt), 4); e = [round(float(v), 4) for v in stt["robot0_eef_pos"]]
        except Exception:
            w, e = None, None
        placed = rt.placed[-1] if rt.placed and idx is not None and rt.placed[-1].get("goal") == idx else None
        look = placed["xyz"] if placed else (self.target["xyz"] if self.target else e)
        where = {"point_xyz": _round4(look) if look else None, "agentview_pixel": self._pixel_of(look) if look else None,
                 "meaning": "release point of the object" if placed else ("last grasp target" if self.target else "gripper position"),
                 "eef_xyz": e, "gripper_width": w}
        ev = {}
        if st.get("placed_check"): ev["placement_check"] = st["placed_check"]
        if placed and recv.get("xyz"): ev["release_above_receptacle_cm"] = round((placed["xyz"][2] - recv["xyz"][2]) * 100, 1)
        if recv: ev["receptacle"] = {k: recv[k] for k in ("class", "how", "xyz", "name_rejected") if k in recv}
        picks = [(s_.get("args", {}).get("prompt"), s_.get("width")) for s_ in st.get("steps", []) if s_.get("tool") == "pi0_pick"]
        if picks: ev["pick_attempts"] = [{"prompt": p_, "gripper_width_after": w_} for p_, w_ in picks]
        if st.get("variant"): ev["variants"] = list(st["variant"])
        if w is not None: ev["holding_now"] = bool(HOLD_LO < w < HOLD_HI)
        rc = recv.get("class"); k = (g or {}).get("kind")
        chk = self.CHECKS.get((k, rc)) or self.CHECKS.get((k, None))
        if exit_ == "grasp_failed" or exit_ == "wrong_object_under_gripper":
            chk = "look at the WRIST image: is the {s} directly under the gripper? If not, the pointing was off - re-point with pixels on the {s} (" + (chk or "") + ")"
        if chk is None and (self.stage or {}).get("kind") == "finish":
            chk = "the task predicate of the whole instruction: every sub-goal above must hold at once"
        check = chk.format(s=(g or {}).get("subject") or "object", o=(g or {}).get("object") or (g or {}).get("subject") or "receptacle") if chk else None
        return {"subgoal": sub, "where": where, "evidence": ev, "check": check}

    def _out(self, exit_, note, chunk="approach"):
        """build the tool result of a chunk call: latest state and images plus the report `chunkact` (exit, note, stages, hand-off)."""
        rep = {"exit": exit_, "note": note, "stages": [{k: v for k, v in s.items() if k != "t0"} | {"elapsed_s": round(time.time() - s["t0"], 1)} for s in self.stages],
               "done_goals": list(self.rt.done), "terminated": self.terminated(), "calls": self.rt.calls}
        if self.stage and self.stage.get("next"):
            rep["next"] = self.stage["next"]
        if MEMORY_FREE and exit_ != "error":
            note = self._plain_note(exit_, rep); rep["note"] = note
        if exit_ in self.HANDOFF_EXITS:
            try:
                h = self._handoff_info(exit_); rep["handoff"] = h
                sg = h["subgoal"]; wh = h["where"]
                bits = []
                if sg.get("text"): bits.append(f"sub-goal {sg['index']}/{sg['total']}: {sg['text']}")
                if sg.get("remaining"): bits.append("remaining: " + "; ".join(sg["remaining"]))
                if wh.get("agentview_pixel"): bits.append(f"look at agentview pixel [row, col] {wh['agentview_pixel']} ({wh['meaning']})")
                if wh.get("gripper_width") is not None: bits.append(f"gripper width {wh['gripper_width']}")
                if h.get("check") and not MEMORY_FREE: bits.append("done means: " + h["check"])
                if MEMORY_FREE: h.pop("check", None)
                if bits: rep["note"] = note + " [" + " | ".join(bits) + "]"
            except Exception as ex:
                rep["handoff_error"] = str(ex)[:120]
        self.rt.log({"chunk": chunk, **rep})
        out = dict(self.last) if self.last.get("state") else {}
        out["chunkact"] = rep
        if exit_ == "error":
            out["error"] = note
        return out

    _PLAIN = {   # fact-only notes per exit, used at memory-free test time
        "terminated": "the task terminated.",
        "need_receptacle_pixels": "the surface where the object must rest could not be located: call approach again with the same pixels AND receptacle_pixels (1-5 agentview pixels on that surface).",
        "receptacle_rejected": "the surface where the object must rest could not be located: call approach again with the same pixels AND receptacle_pixels (1-5 agentview pixels on that surface).",
        "wrong_object_under_gripper": "the object under the gripper does not match the target: check the wrist image; call approach again with the same pixels to confirm it, or with pixels on another object.",
        "not_covered": "this instruction or sub-goal is not covered by the tool: continue with the primitives.",
        "done_covered": "every covered sub-goal was executed but the task did not terminate.",
    }

    def _plain_note(self, exit_, rep):
        """memory-free test time: the note states the exit and the facts (which sub-goal, what the tool asks for), never a
        memory-derived explanation or advice; the structured `handoff` block (facts only) is appended by _out as usual."""
        if exit_ == "need_pixels":
            nx = rep.get("next") or {}; obj = nx.get("object") or "the next object"
            if nx.get("reason") == "pixels_on_table":
                return f"the pixels given are on the table surface, not on an object: call approach again with pixels ON '{obj}'."
            return f"stopped before '{obj}': call approach with pixels on it."
        if exit_ in self._PLAIN:
            return self._PLAIN[exit_]
        return f"stopped with exit `{exit_}`; state and images are from that point."

    # ---- sub-goal sequencing --------------------------------------------------------------------------------------------
    def _next_goal(self, goals):
        """index of the first covered sub-goal that is not done, or None."""
        for i, g in enumerate(goals):
            if i not in self.rt.done and g["chunk"]:
                return i
        return None

    def _run_pre_steps(self, goals, gi):
        """fixture steps that precede the placement and must come first (open the drawer the object goes into)."""
        for i in range(gi):
            g = goals[i]
            if i in self.rt.done or not g["chunk"]:
                continue
            if g["kind"] == "open":
                self.open_drawer(g, i)
            # a 'turn_on' before a placement on the stove is deferred (SOURCES['order'])

    def _run_from(self, goals, gi):
        """execute the approached placement (gi), then every following covered goal; stop at the first unmet precondition."""
        if gi is not None:
            self.pick_place(goals[gi], gi)
        while True:
            # deferred fixture steps first (turn_on that preceded a placement), then the next goal in order
            nxt = self._next_goal(goals)
            if nxt is None:
                return
            g = goals[nxt]
            if g["kind"] == "open":
                self.open_drawer(g, nxt)
            elif g["kind"] == "close":
                if "microwave" in (g.get("subject") or "") or "microwave" in (g.get("object") or "") or self._microwave is not None and "drawer" not in (g.get("subject") or ""):
                    self.microwave_close(g, nxt)
                else:
                    self.close_drawer(g, nxt)
            elif g["kind"] == "turn_on":
                # defer when a placement onto the stove is still pending and not yet approached
                pend = [j for j in range(len(goals)) if j not in self.rt.done and goals[j]["kind"] == "place" and "stove" in (goals[j]["object"] or "")]
                if pend and gi is None and self.target is None:
                    self.stage = self.begin("defer", g)
                    self.stage["next"] = {"action": "approach", "object": goals[pend[0]]["subject"]}
                    raise Stop("need_pixels", f"grasp '{goals[pend[0]]['subject']}' before the knob (a knob contact tilts the wrist): call approach with pixels on it")
                if pend:
                    self._chain_next(goals, pend[0]); continue
                self.turn_stove(g, nxt)
            elif g["kind"] in ("place", "beside", "push"):
                self._chain_next(goals, nxt)
            else:
                raise Stop("not_covered", f"sub-goal '{g['predicate']} {g['subject']}' is not covered: continue with the primitives")

    def _chain_next(self, goals, nxt):
        """locate the next object by name (precondition for chaining); otherwise hand back to the planner."""
        g = goals[nxt]; phrase = L.short_phrase(g["subject"])
        st = self.begin("locate", g)
        r = self._seg(prompt=phrase)
        xyz = None
        if r is not None:
            xyz = list(r["world_xyz"]); fp = self._footprint(r)
            if fp is not None and np.hypot(fp[0] - xyz[0], fp[1] - xyz[1]) < 0.10:
                xyz = [fp[0], fp[1], max(xyz[2], fp[2])]
            st["score"] = round(float(r.get("score") or 0), 3)
            for p in self.rt.placed:                       # the mask is the object already placed, not the next one
                if np.hypot(p["xyz"][0] - xyz[0], p["xyz"][1] - xyz[1]) < 0.12:
                    xyz = None; st["rejected"] = "same spot as a placed object"; break
        if xyz is None:
            st["next"] = {"action": "approach", "object": g["subject"]}
            raise Stop("need_pixels", f"'{phrase}' could not be located by name: call approach with pixels on it (prompt = '{g['subject']}')")
        st["xyz"] = _round4(xyz)
        self._approach_object(g, nxt, phrase, None, xyz=xyz)
        self.pick_place(g, nxt)

    # ---- approach: locate the object and park the open gripper above it -------------------------------------------------
    def _approach_object(self, goal, gi, prompt, pixels, xyz=None):
        """resolve the object of sub-goal gi to a world point (planner pixels, a text prompt, or a given xyz), check that the
        point is plausible, hover the open gripper above it, refine from the wrist camera and record it as self.target."""
        rt = self.rt
        if getattr(self, "_knob_cache", None) is None and any(g["kind"] == "turn_on" for g in L.all_goals(rt.lang())):
            try:                                                # locate the stove knob while the scene is still clear (before a pot stands on the stove)
                self._knob_cache = self._knob()
            except Exception:
                self._knob_cache = None
        phrase = L.short_phrase(goal["subject"]); noun = phrase.split()[-1]
        st = self.begin("approach", goal)
        if gi in getattr(rt, "redo", []):
            st["redo"] = True
        if xyz is None:
            if pixels and TABLE_GUARD:
                keep, n_tab = [], 0
                for px in list(pixels)[:5]:                      # table guard: the point mask of a pixel on the table covers a large part of the image,
                    try:                                         # while the mask of any object stays small (threshold family.TABLE_MASK_FRAC)
                        r_ = self.rt.orig["segment"](point=[int(px[0]), int(px[1])], camera="agentview", step=-1)   # raw tool: _seg() drops results without world_xyz
                    except Exception:
                        r_ = None
                    npx = None                                   # mask size as a fraction of the image: pixel count when the tool reports it, else its box
                    if isinstance(r_, dict):
                        try:                                     # the tool returns the mask size only in its saved segment artifact
                            blob = self.tk.state.load(r_["segment_artifact"], step=r_.get("step")) if r_.get("segment_artifact") else {}
                            if isinstance(blob, dict) and blob.get("n_pixels") is not None:
                                npx = float(blob["n_pixels"])
                        except Exception:
                            npx = None
                        if npx is None and isinstance(r_.get("box"), (list, tuple)) and len(r_["box"]) == 4:
                            bx = [float(v) for v in r_["box"]]; npx = max(0.0, bx[2] - bx[0]) * max(0.0, bx[3] - bx[1])
                    st.setdefault("table_guard", []).append(None if npx is None else round(npx / (1024.0 * 1024.0), 3))
                    if npx is not None and float(npx) > F.TABLE_MASK_FRAC * 1024 * 1024:
                        n_tab += 1
                    else:
                        keep.append(px)
                if n_tab:
                    st["pixels_on_table"] = n_tab
                    if not keep:
                        self.stage["next"] = {"action": "approach", "object": goal["subject"], "reason": "pixels_on_table"}
                        raise Stop("need_pixels", f"the pixels given are on the table surface, not on an object: call approach again with 1-5 [row, col] "
                                                  f"pixels ON the {phrase} in the 1024x1024 agentview_high.png")
                    pixels = keep                                # some pixels are on an object: use only those
            if pixels:
                pts = self._bp(pixels)
                if not pts:
                    raise Stop("error", "none of the pixels back-projected to a world point")
                xyz = np.median(np.asarray(pts, dtype=float), 0).tolist(); st.update(how="pixels", n_pixels=len(pts))
                if off_workspace(xyz, self._fr()):
                    st["rejected_xyz"] = _round4(xyz)
                    raise Stop("need_pixels", f"the pixels back-projected to {_round4(xyz)}, which is not on the table (wall / floor / robot base): "
                                              f"call approach again with 1-5 [row, col] pixels ON the {phrase} in the 1024x1024 agentview_high.png")
                if HEIGHT_GUARD:
                    cls_ = L.obj_class(phrase); tail_ = (goal["subject"] or "")[len(phrase):].lower(); fr_ = self._fr()
                    elev_phr = any(w in tail_ for w in ELEVATED_WORDS)
                    if not elev_phr:                             # the planner's plain instruction may drop "on the top of the cabinet":
                                                                 # look for the source clause in the environment's own task language
                        clause_, fix_ = self._env_source_clause(noun)
                        if clause_ is not None:
                            elev_phr = True; st["elevated_from_env_lang"] = clause_
                    dz_ = float(xyz[2] - fr_["table"]); st["height_guard"] = {"class": cls_, "dz": round(dz_, 3), "elevated_phrase": elev_phr}
                    if cls_ in F.TABLE_OBJECT["classes"] and not elev_phr and dz_ > F.TABLE_OBJECT["max_above_table"]:
                        st["rejected_xyz"] = _round4(xyz); self.stage["next"] = {"action": "approach", "object": goal["subject"], "reason": "pixels_on_fixture"}
                        raise Stop("need_pixels", f"the pixels back-projected to a point {dz_ * 100:.0f} cm above the table ({_round4(xyz)}): that is a fixture "
                                                  f"(rack / cabinet / stove), not the {phrase}, which stands on the table. Call approach again with 1-5 [row, col] "
                                                  f"pixels ON the {phrase} in the 1024x1024 agentview_high.png")
            else:
                r = self._seg(prompt=str(prompt))
                if r is None:
                    raise Stop("error", f"'{prompt}' was not found by name; call approach again with 1-3 agentview pixels on the object")
                xyz = list(r["world_xyz"]); st.update(how="prompt", score=round(float(r.get("score") or 0.0), 3))
        if pixels and INSTANCE_RULE:
            try:                                                # "the X next to / between Y": use the instance of X nearest the reference object(s)
                alt = self._relational_instance(goal["subject"], phrase, xyz, st)
                if alt is not None:
                    xyz = alt
            except Exception as ex:
                st["instance_error"] = str(ex)[:80]
        cls = L.obj_class(phrase)
        if cls == "pot":
            try:                                                # the handle search measures from the body centre / top: re-centre from the cloud
                Pc = rt.world_points(); fr_ = self._fr()
                dd = np.hypot(Pc[:, 0] - xyz[0], Pc[:, 1] - xyz[1])
                near = Pc[(dd < 0.07) & (Pc[:, 2] > fr_["table"] + 0.03) & (Pc[:, 2] < fr_["table"] + 0.22)]
                if len(near) >= 80:
                    top = float(np.percentile(near[:, 2], 99.5)); cap = near[near[:, 2] > top - 0.02]   # the lid's highest point (99.5th height percentile)
                    cxy = cap[:, :2].mean(0); shift = float(np.hypot(cxy[0] - xyz[0], cxy[1] - xyz[1]))
                    st["pot_recentred"] = {"from": _round4(xyz), "to": _round4([float(cxy[0]), float(cxy[1]), top]), "shift_cm": round(shift * 100, 1)}
                    if shift < 0.06:
                        xyz = [float(cxy[0]), float(cxy[1]), top]
            except Exception as ex:
                st["pot_recentre_error"] = str(ex)[:80]
        recv = None
        self._front_early = None
        if goal["kind"] == "push" and PUSH_DERIVE:             # measure the stove while the scene is still unoccluded (before the pick): with the
            self._front_early = self._front_of_stove()          # plate in the gripper the stove mask grows by the arm
            st["front_early"] = None if self._front_early is None else _round4(self._front_early)
            st["front_dbg"] = getattr(self, "_front_dbg", None)
        if (goal["kind"] == "beside" or (goal["kind"] == "push" and self._front_early is None)) and not self.recv_pixels:
            raise Stop("need_receptacle_pixels", f"'{goal['predicate']} {goal['object']}' is a placement whose target region the chunk cannot derive: "
                                                 "call approach again with the same pixels AND receptacle_pixels (1-5 agentview pixels on the spot where "
                                                 f"the {phrase} must end up); the chunk will grasp it and carry it there")
        if goal["kind"] in ("place", "beside", "push") and (goal["object"] or goal["kind"] == "push"):
            rc = L.recv_class(goal["object"]) if goal["kind"] != "push" else "stove"
            if rc not in NO_PLACE:
                try:
                    recv = self._receptacle(goal, rc, self.recv_pixels); self.recv_pixels = None
                    st["receptacle_early"] = recv.get("how")
                except Stop as s_:
                    st["receptacle_early"] = f"deferred: {s_.exit}"
        try:
            occ0 = P.occupancy(self._map(), xyz)
        except Exception:
            occ0 = None
        fr = self._fr()
        above = [xyz[0], xyz[1], max(xyz[2] + F.PRE_DZ.get(cls, F.PRE_DZ["other"]), fr["table"] + F.PRE_MIN_ABOVE_TABLE)]
        if fr["zmax"]:
            above[2] = min(above[2], fr["zmax"])
        st["pre_z"] = round(above[2], 3)
        if self.holding():                                   # a previous object is still held (should not happen): clear it
            self.step("release")
        self.move(above, -1, max_steps=80)
        e = self.eef()
        if np.hypot(e[0] - above[0], e[1] - above[1]) > 0.03:       # the controller stalled short of the target (SG guide): retry via a midpoint
            mid = [(e[0] + above[0]) / 2, (e[1] + above[1]) / 2, above[2]]
            self.step("move_to", xyz=mid, gripper=-1, max_steps=60)
            self.step("move_to", xyz=above, gripper=-1, max_steps=80)
            e = self.eef()
        st["reached_xy_err"] = round(float(np.hypot(e[0] - above[0], e[1] - above[1])), 4)
        st["refined"] = None; under = None
        try:
            ref = P.refine(self._map(cam="wrist"), e, e[2])
            if ref is not None:
                rxy, n, ext = ref
                shift = float(np.hypot(rxy[0] - e[0], rxy[1] - e[1]))
                st["refine_candidate"] = {"xy": _round4(rxy), "n": n, "extent": round(ext, 3), "shift": round(shift, 4)}
                under = shift <= REFINE_MAX_SHIFT
                if ext <= P.REFINE_MAX_EXTENT and 0.01 < shift <= REFINE_MAX_SHIFT:
                    self.step("move_to", xyz=[rxy[0], rxy[1], e[2]], gripper=-1, max_steps=40)
                    e = self.eef(); st["refined"] = _round4(rxy)
        except Exception as ex:
            st["refine_error"] = str(ex)[:120]
        self.target = {"xyz": [e[0], e[1], xyz[2]], "phrase": phrase, "noun": noun, "cur": gi, "occ0": occ0, "anchor": list(xyz), "cls": cls, "recv": recv}
        st["target_xyz"] = _round4(self.target["xyz"])
        # precondition for the automatic grasp: something stands under the gripper near the anchor.  A planner that re-points
        # the SAME spot (within 2 cm) after a wrong_object_under_gripper hand-off has looked at the wrist image and confirms it.
        prev_wrong = getattr(self, "_wrong_obj_xy", None)
        confirmed = prev_wrong is not None and float(np.hypot(prev_wrong[0] - xyz[0], prev_wrong[1] - xyz[1])) <= 0.02
        self._wrong_obj_xy = None
        if under is False and st["reached_xy_err"] < 0.03 and not confirmed:
            self._wrong_obj_xy = [xyz[0], xyz[1]]
            raise Stop("wrong_object_under_gripper", "the wrist camera sees the nearest object more than 5 cm from the pointed spot: look at the "
                                                     "wrist image; if the gripper IS above the correct object call approach again with the same pixels "
                                                     "(that confirms it and the grasp proceeds), otherwise approach again with better pixels")
        if confirmed and under is False:
            st["variant"].append("confirmed_by_repoint")

    def _relational_instance(self, subject, phrase, xyz, st):
        """'black bowl next to the cookies box' / 'bowl between the plate and the ramekin' / 'bowl not between ...': when several
        instances of the class stand on the table, the subject names the one nearest (farthest, when negated) to the reference
        object(s).  Instances = table-top blobs of the world map with the same size signature as the blob the planner pointed at
        (SAM3 text prompts return the same most-salient instance whatever the wording); references = SAM3 by name,
        falling back to its best low-score hit when a blob stands there.
        Returns the [x, y, z] of the named instance when it is NOT the one the planner pointed at, else None."""
        tail = (subject or "")[len(phrase):].strip().lower()
        if tail.startswith("not "):
            negate, tail = True, tail[4:].strip()
        else:
            negate = False
        m = re.match(r"(next to|near|between)\s+(.*)$", tail)
        if not m:
            return None
        rel, rest = m.group(1), m.group(2)
        names = [re.sub(r"^(the|a)\s+", "", n.strip()) for n in (rest.split(" and ") if rel == "between" else [rest])]
        names = [n for n in names if n and n != phrase]
        if not names or (rel == "between" and len(names) != 2):
            return None
        fr = self._fr(); W = self._map()
        blobs = P.table_blobs(W, fr["table"])
        info = {"rel": ("not " if negate else "") + rel, "refs": names, "n_blobs": len(blobs)}; st["instance_rule"] = info
        near_blob = lambda q, r=0.06: min((b for b in blobs if np.hypot(b["xy"][0] - q[0], b["xy"][1] - q[1]) < r), key=lambda b: np.hypot(b["xy"][0] - q[0], b["xy"][1] - q[1]), default=None)
        Wf = np.asarray(W, dtype=np.float64)[::2, ::2]; fin = np.isfinite(Wf).all(-1)
        def on_object(q, r=0.04):                                # table-top points (above the table) within r of q: the hit lies on SOME object
            d = np.hypot(Wf[..., 0] - q[0], Wf[..., 1] - q[1])
            return int((fin & (d < r) & (Wf[..., 2] > fr["table"] + 0.012) & (Wf[..., 2] < fr["table"] + 0.20)).sum()) >= 15
        refs = []
        for n in names:
            r = self._seg(prompt=n); how = "name"
            if r is None:                                        # low-score fallback, accepted only when table-top points stand at the hit
                r = self._seg(prompt=n, min_score=0.0); how = "low-score+object"
                if r is None or not on_object(r["world_xyz"]):
                    info["skipped"] = f"'{n}' not found"; return None
            refs.append([float(r["world_xyz"][0]), float(r["world_xyz"][1])]); info.setdefault("ref_how", []).append(how)
        T = np.mean(np.asarray(refs), 0)
        b0 = near_blob(xyz, 0.08)
        if b0 is None:                                           # the pointed instance merged with a fixture / the cabinet blob (bowl on the
            d = np.hypot(Wf[..., 0] - xyz[0], Wf[..., 1] - xyz[1])   # stove): size signature from the points around the planner's point
            loc = Wf[fin & (d < 0.09) & (Wf[..., 2] > fr["table"] + 0.012) & (Wf[..., 2] < float(xyz[2]) + 0.06)]
            if len(loc) < 100:
                info["skipped"] = "no blob at the planner's point"; return None
            b0 = {"xy": [float(xyz[0]), float(xyz[1])], "extent": float(min(0.18, max(np.ptp(loc[:, 0]), np.ptp(loc[:, 1])))),
                  "height": float(np.percentile(loc[:, 2], 95) - np.percentile(loc[:, 2], 5)), "px": int(len(loc)) * 4, "local": True}
        h0 = b0["height"]                                       # instances = connected components of the height band 0.5-1.6 x the pointed object's height
        comps = P.table_blobs(W, fr["table"], z_lo=0.5 * h0, z_hi=1.6 * h0, min_px=1000)   # (for a bowl this is its rim ring); other objects fall outside the band or differ in width
        c0 = near_blob.__func__(xyz, 0.08, comps) if hasattr(near_blob, "__func__") else min((q for q in comps if np.hypot(q["xy"][0] - xyz[0], q["xy"][1] - xyz[1]) < 0.08), key=lambda q: np.hypot(q["xy"][0] - xyz[0], q["xy"][1] - xyz[1]), default=None)
        if c0 is None:
            info["skipped"] = "no band component at the planner's point"; return None
        inst = [[float(xyz[0]), float(xyz[1]), "planner"]]
        for q in comps:
            if q is c0 or any(np.hypot(q["xy"][0] - rf[0], q["xy"][1] - rf[1]) < 0.05 for rf in refs):
                continue
            if abs(q["extent"] - c0["extent"]) <= F.INSTANCE_RULE["sig_tol"] * c0["extent"]:
                inst.append([q["xy"][0], q["xy"][1], f"band ext {q['extent']:.3f}"])
        info["band"] = {"h0": round(h0, 3), "ext0": round(c0["extent"], 3), "n_comps": len(comps)}
        d = [float(np.hypot(u[0] - T[0], u[1] - T[1])) for u in inst]
        order = sorted(range(len(inst)), key=lambda k: (-d[k] if negate else d[k]))
        best = order[0]
        info.update(ref_xy=_round4(T.tolist()), planner_blob={"extent": round(b0["extent"], 3), "height": round(b0["height"], 3), "local": b0.get("local", False)},
                    instances=[[_round4(u[:2]), round(dk * 100, 1), u[2]] for u, dk in zip(inst, d)], chosen=inst[best][2])
        if len(inst) < 2 or best == 0 or abs(d[best] - d[0]) < F.INSTANCE_RULE["margin"]:
            return None
        info["override_cm"] = round(float(np.hypot(inst[best][0] - xyz[0], inst[best][1] - xyz[1])) * 100, 1)
        return [inst[best][0], inst[best][1], float(xyz[2])]

    # ---- receptacle -------------------------------------------------------------------------------------------------------
    def _receptacle_by_name(self, goal, rcls, recv_phr, fr):
        """the receptacle found by text segmentation -> ([x, y, z_top], info) or None."""
        info = {}
        if rcls == "rack":
            names = ["the wooden rack", "the wine rack", "rack", "the wooden wine rack"]
        elif rcls == "caddy":
            names = ["the desk caddy", "caddy"]
        elif rcls == "plate" and ("left" in recv_phr or "right" in recv_phr):     # "the left plate" = image-left [10_task_t4]; SAM3 resolves the side
            side = "left" if "left" in recv_phr else "right"
            names = [f"the plate on the {side}", f"the {side} plate"]
        elif rcls in ("stove", "cabinet", "basket", "plate", "bowl"):
            names = [rcls]
        else:
            names = [recv_phr]
        r = None
        for nm in names:
            r = self._seg(prompt=nm)
            if r is not None:
                info.update(how="name", prompt=nm, score=round(float(r.get("score") or 0), 3)); break
        if r is None:
            return None
        xyz = list(r["world_xyz"]); fp = self._footprint(r)
        if fp is not None and np.hypot(fp[0] - xyz[0], fp[1] - xyz[1]) < 0.15:
            ztop = self._top_z(fp)
            xyz = [fp[0], fp[1], ztop if ztop is not None else xyz[2]]; info["centre_from"] = "footprint"
            W = self._map(); H, Wd = W.shape[:2]; b = r["box"]
            info["clipped"] = bool(b[0] <= 4 or b[1] <= 4 or b[2] >= Wd - 5 or b[3] >= H - 5); info["_box"] = [int(round(float(v))) for v in b]
            if rcls == "plate" and info["clipped"] and PLATE_DISC:   # a plate cut by the image border: complete the disc before taking its centre
                dc = P.disc_centre(W, b)
                if dc is not None and np.hypot(dc[0] - xyz[0], dc[1] - xyz[1]) < 0.05:
                    info["centre_before_disc"] = _round4([xyz[0], xyz[1]]); xyz = [dc[0], dc[1], xyz[2]]; info["centre_from"] = "footprint + clipped-disc completion"
            if rcls == "caddy":                     # the "back compartment" = the shallow pocket on the robot's side [10_task_t5]
                pk_ = self._caddy_pocket(W, fp, fr)
                if pk_ is not None:
                    xyz = pk_; info["pocket"] = "near side (min x) + 0.05"
        return xyz, info

    def _caddy_pocket(self, W, fp, fr):
        """placement point for the caddy's back compartment from the caddy's points (shared by the name path
        and the planner-pixel path)."""
        try:
            A = W.reshape(-1, 3); A = A[np.isfinite(A).all(1)]
            m = (np.hypot(A[:, 0] - fp[0], A[:, 1] - fp[1]) < 0.20) & (A[:, 2] > fr["table"] + 0.03)
            if m.sum() > 200:
                xmin = float(np.percentile(A[m][:, 0], 5))
                return [xmin + 0.05, float(fp[1]), fr["table"]]
        except Exception:
            pass
        return None

    def _receptacle(self, goal, rcls, pixels):
        """locate the receptacle of a placement sub-goal (by name, from planner pixels, or from geometry for the drawer and the
        microwave) and apply the layout rules for a second object -> info dict with '_xyz' (placement point), or raises Stop."""
        recv_phr = L.short_phrase(goal["object"]); fr = self._fr()
        info = {"class": rcls, "phrase": recv_phr}
        if rcls == "microwave":
            mw = self._microwave_geometry(fr)
            if mw is None:
                raise Stop("receptacle_rejected", "the microwave body / open door could not be located from the point cloud: continue with the primitives")
            info.update(how="geometry", **{k: (_round4(v) if isinstance(v, (list, tuple)) else v) for k, v in mw.items() if k != "_raw"})
            info["_xyz"] = list(mw["inside"]); info["xyz"] = _round4(mw["inside"]); info["height_above_table"] = round(mw["inside"][2] - fr["table"], 3)
            return info
        W = None
        if pixels:
            pts = self._bp(pixels)
            if not pts:
                raise Stop("receptacle_rejected", "none of the receptacle pixels back-projected to a world point")
            A = np.asarray(pts, dtype=float); xyz = np.median(A, 0).tolist()
            info.update(how="pixels", n=len(pts), spread=round(float(np.ptp(A[:, :2], 0).max()), 3))
            if off_workspace(xyz, fr):
                raise Stop("receptacle_rejected", f"the receptacle pixels back-projected to {_round4(xyz)}, which is not on the table: pass "
                                                  f"receptacle_pixels ON the {recv_phr} (1024x1024 agentview_high.png), or omit them for a named receptacle")
            if goal["kind"] == "place" and rcls in ("basket", "plate", "bowl", "stove", "cabinet"):   # push / beside: the pixels ARE the zone
                named = self._receptacle_by_name(goal, rcls, recv_phr, fr)
                if named is not None and np.hypot(named[0][0] - xyz[0], named[0][1] - xyz[1]) <= 0.15:
                    info.update(named[1]); info.update(how="pixels->name", pixel_xyz=_round4(xyz), pixel_to_name_cm=round(float(np.hypot(named[0][0] - xyz[0], named[0][1] - xyz[1]) * 100), 1))
                    xyz = named[0]
                elif named is not None:
                    info["name_rejected"] = f"named instance {np.hypot(named[0][0] - xyz[0], named[0][1] - xyz[1]) * 100:.0f} cm from the pixels"
            if info.get("how") == "pixels" and rcls == "caddy":   # planner pixels only identify the caddy; the point goes to the pocket
                r = self._seg(point=list(pixels)[0]); fp = self._footprint(r) or [xyz[0], xyz[1]]
                pk_ = self._caddy_pocket(self._map(), fp, fr)
                if pk_ is not None:
                    xyz = pk_; info.update(pocket="near side (min x) + 0.05", centre_from="caddy pocket from pixels")
            if info.get("how") == "pixels" and rcls not in ("stove", "cabinet", "drawer", "rack", "caddy"):
                r = self._seg(point=list(pixels)[0]); fp = self._footprint(r)
                if fp is not None and np.hypot(fp[0] - xyz[0], fp[1] - xyz[1]) <= 0.05:
                    xyz = [fp[0], fp[1], xyz[2]]; info["centre_from"] = "point mask footprint"
        else:
            if rcls == "drawer":
                xyz, info2 = self._drawer_target(goal, fr); info.update(info2); info["xyz"] = _round4(xyz); info["_xyz"] = xyz
                return info
            named = self._receptacle_by_name(goal, rcls, recv_phr, fr)
            if named is not None and off_workspace(named[0], fr):          # a mask that leaked to the background
                info["name_rejected_xyz"] = _round4(named[0]); named = None
            if named is None:
                prev_ = [p for p in self.rt.placed if p["recv"] == recv_phr and p.get("kind", "place") == "place"]
                if prev_:                                                   # the same receptacle located for the earlier object
                    xyz = [prev_[-1]["xyz"][0], prev_[-1]["xyz"][1], float(prev_[-1]["xyz"][2]) - 0.03]; info.update(how="first placement")
                else:
                    raise Stop("receptacle_rejected", f"the receptacle '{recv_phr}' was not found by name; call approach again with the same pixels AND receptacle_pixels (1-3 pixels on the surface where the object must rest)")
            else:
                xyz = named[0]; info.update(named[1])
        dz = xyz[2] - fr["table"]
        info["height_above_table"] = round(dz, 3)
        if rcls in ELEVATED_RECV and dz < 0.10:
            raise Stop("receptacle_rejected", f"the receptacle point lies at table height ({dz * 100:.0f} cm above the table) but the instruction names "
                                              f"'{recv_phr}', a raised surface: pass receptacle_pixels on the surface where the object must rest.")
        if rcls in ("plate", "bowl", "basket", "stove", "tray") and dz > 0.12 and info.get("how") in ("pixels", "pixels->name"):
            raise Stop("need_receptacle_pixels", f"the point for '{recv_phr}' lies {dz * 100:.0f} cm above the table: the pixel hit the arm or the held object, "
                                                 f"not the {rcls}; pass receptacle_pixels on the {rcls} itself, away from the gripper")
        if rcls == "drawer" and dz < 0.10 and L.drawer_which(goal["object"]) != "bottom":
            raise Stop("receptacle_rejected", f"the point for '{recv_phr}' lies at table height: the drawer interior is higher; pass receptacle_pixels on the open drawer's floor")
        prev = [p for p in self.rt.placed if p["recv"] == recv_phr and p.get("kind", "place") == "place"]
        # two objects onto the SAME open surface (stove plate / plate: "put both moka pots on the stove"): side by side along the
        # surface's longer axis
        goals_ = L.all_goals(self.rt.lang()); same = [g for g in goals_ if g["kind"] == "place" and g.get("object") and L.short_phrase(g["object"]) == recv_phr]
        if goal["kind"] == "place" and rcls == "basket" and len(same) >= 2 and not prev:
            info["_recv_centre"] = [float(xyz[0]), float(xyz[1])]                      # first of two items into the basket: remember the basket centre
            xyz = [xyz[0] + F.FIRST_ITEM_FRONT, xyz[1], xyz[2]]                        # so the second can be placed beside the first, not on it
            info.update(pair_layout="first of two into the basket: +x (front) of the centre")
        if goal["kind"] == "place" and rcls in ("stove", "plate") and len(same) >= 2:
            ax = np.asarray([1.0, 0.0])
            try:
                if prev and prev[-1].get("pair_axis") is not None:       # keep the axis chosen for the first object (the surface's mask
                    ax = np.asarray(prev[-1]["pair_axis"])                # changes once something stands on it)
                else:                                                     # the surface's own points (0.5-3.5 cm above the table, within
                    A_ = self.rt.world_points(); tab_ = fr["table"]       # 20 cm): the longer extent is the layout axis
                    S_ = A_[(np.hypot(A_[:, 0] - xyz[0], A_[:, 1] - xyz[1]) < 0.20) & (A_[:, 2] > tab_ + 0.005) & (A_[:, 2] < tab_ + 0.035)]
                    if len(S_) > 300:
                        ex, ey = np.percentile(S_[:, 0], 97) - np.percentile(S_[:, 0], 3), np.percentile(S_[:, 1], 97) - np.percentile(S_[:, 1], 3)
                        ax = np.asarray([1.0, 0.0]) if ex >= ey else np.asarray([0.0, 1.0]); info["surface_extent_cm"] = [round(ex * 100, 1), round(ey * 100, 1)]
            except Exception:
                pass
            k = 0 if not prev else 1
            sgn = -1.0 if k == 0 else 1.0
            z_ = xyz[2]
            if prev:                                            # the second: base = where the first was released (it sat on the centre),
                p0 = np.asarray(prev[-1]["xyz"][:2])            # on the side away from the hinge/knob chosen below; descend to the
                xyz = [float(p0[0]), float(p0[1]), xyz[2]]      # height the first rested at (re-segmenting the surface returns the
                sgn = 1.0                                       # first object's top or the background)
                z_ = float(prev[-1]["xyz"][2]) - 0.03
                info["surface_z_from"] = "first item's release height"; info["base_from"] = "first item's release point"
            off_ = 0.045 if k == 0 else 0.09
            xyz = [float(xyz[0] + sgn * ax[0] * off_), float(xyz[1] + sgn * ax[1] * off_), z_]
            info.update(pair_layout=f"{'first' if k == 0 else 'second'} of two, axis {ax.tolist()}, side {sgn:+.0f}"); info["_pair_axis"] = ax.tolist()
        elif prev and goal["kind"] == "place" and rcls in ("basket", "stove", "plate"):
            # re-segmenting the receptacle after the first item returns the first item's top / the rim as the surface.  The second
            # item goes into the SAME cavity: xy = first release point wedged toward the closed back wall (-x, away from the open
            # front rim [global basket-two-cans-wedge-not-stack]), z = the first item's release height (the cavity floor estimate).
            p0 = prev[-1]; base = np.asarray(p0["xyz"][:2]); from_ = "first release point"
            u = np.asarray([-1.0, 0.0])
            shift = F.SECOND_ITEM_WEDGE if rcls == "basket" else 0.08
            xyz = [float(base[0] + u[0] * shift), float(base[1] + u[1] * shift), float(p0.get("floor_z", xyz[2]))]
            info.update(second_item_shift=round(shift, 3), second_item_from=from_, floor_z_from="first item" if p0.get("floor_z") is not None else "receptacle")
            info["_first_xy"] = [float(p0["xyz"][0]), float(p0["xyz"][1])]
            if rcls == "basket" and p0.get("recv_xyz") is not None:         # keep the basket centre seen at the first placement
                info["_recv_centre"] = list(p0["recv_xyz"][:2])

        if goal["kind"] == "beside" and not pixels:          # "to the right of the plate" = +y image-right [10_swap_t6]
            sgn = 1.0 if goal["predicate"] == "right_of" else -1.0
            xyz = [xyz[0], xyz[1] + sgn * F.RIGHT_OF_DY, fr["table"]]; info["beside"] = goal["predicate"]
        info["xyz"] = _round4(xyz); info["_xyz"] = xyz
        return info

    # ---- pick result, judged from gripper width and lift (SOURCES['held']) ----------------------------------------------
    def _signature(self, res, lift_thresh):
        """outcome of a VLA grasp -> (signature, details): 'H' held, 'O' gripper open, 'E' closed on air, 'C' closed on something but not lifted."""
        rl = _primitive_result(res); w = width(self.state())
        lifted = float(rl.get("peak_lift_m") or 0) >= lift_thresh
        if w <= HOLD_LO:
            sig = "E"
        elif w >= HOLD_HI:
            sig = "O"
        else:
            sig = "H" if lifted else "C"
        return sig, {"width": round(w, 4), "peak_lift": round(float(rl.get("peak_lift_m") or 0), 3), "chunks_used": rl.get("chunks_used"), "pick_success": rl.get("success")}

    def _gone(self, t):
        """True when the object is no longer at its original spot (the VLA carried it away) while the gripper is elsewhere."""
        e = self.eef()
        if not t.get("occ0") or t["occ0"] < 80 or np.hypot(e[0] - t["anchor"][0], e[1] - t["anchor"][1]) < 0.10:
            return False
        try:
            now = P.occupancy(self._map(), t["anchor"])
        except Exception:
            return False
        return now is not None and now <= 0.3 * t["occ0"]

    # ---- pick_and_place ----------------------------------------------------------------------------------------------------
    def pick_place(self, goal, gi):
        """the pick-and-place chunk with automatic re-grasp: when the object leaves the gripper during the carry / descent, re-locate it by name and run the
        pick-and-place again inside the same chunk call (up to family.CARRY_REGRASP times) instead of handing `lost_in_carry` back to the
        planner (one planner round each)."""
        t0 = dict(self.target) if self.target else None
        for regrasp in range(int(F.CARRY_REGRASP) + 1):
            try:
                return self._pick_place_once(goal, gi)
            except Stop as s_:
                if s_.exit not in ("lost_in_carry", "lost_in_descent") or regrasp >= int(F.CARRY_REGRASP) or t0 is None:
                    raise
                nt = self._relocate_lost(t0, goal)
                if nt is None:
                    raise
                try:
                    self.stages[-1]["carry_regrasp"] = {"n": regrasp + 1, "exit": s_.exit, "found_at": _round4(nt["xyz"])}
                except Exception:
                    pass
                self.target = nt

    def _relocate_lost(self, t0, goal):
        """the dropped object: SAM3 by its phrase, must lie on the table (not on a fixture, not already at the receptacle) -> new target dict."""
        try:
            fr = self._fr()
            if width(self.state()) < HOLD_HI:
                self.step("release", max_steps=15)
            e = self.eef(); self.step("move_to", xyz=[e[0], e[1], max(e[2], fr["table"] + 0.22)], gripper=-1, max_steps=40)
            a0 = t0.get("anchor") or t0.get("xyz") or list(e); recv = t0.get("recv") or {}
            rx = recv.get("_xyz") if isinstance(recv, dict) else None
            cands = []
            for pr in (t0["phrase"], t0.get("noun") or "", {"can": "the can", "box": "the box", "bowl": "the bowl", "cup": "the mug", "tall": "the bottle", "pot": "the pot"}.get(t0.get("cls") or "", "")):
                if not pr:
                    continue
                r = self._seg(prompt=pr)
                if r is None:
                    continue
                xyz_ = [float(v) for v in r["world_xyz"][:3]]
                dpath = min(float(np.hypot(xyz_[0] - a0[0], xyz_[1] - a0[1])), float(np.hypot(xyz_[0] - rx[0], xyz_[1] - rx[1])) if rx is not None else 9.0)
                cands.append((dpath, pr, xyz_))
            try:
                self.stages[-1]["regrasp_search"] = [(round(d_, 3), pr) for d_, pr, _ in cands]
            except Exception:
                pass
            if not cands:
                return None
            cands.sort(key=lambda c_: c_[0]); _, pr_used, xyz = cands[0]
            if cands[0][0] > 0.35:
                return None                                        # nothing of that kind near the pick spot or the receptacle
            near_origin = float(np.hypot(xyz[0] - a0[0], xyz[1] - a0[1])) < 0.12
            if (xyz[2] > fr["table"] + 0.15 and not near_origin) or off_workspace(xyz, fr):   # it must lie on the table; an object that slipped
                return None                                                            # right at the lift from an elevated source is allowed there
            if rx is not None and float(np.hypot(xyz[0] - rx[0], xyz[1] - rx[1])) < 0.06:
                return None                                        # it is at the receptacle already: let the planner judge
            nt = dict(t0); nt["xyz"] = [xyz[0], xyz[1], xyz[2]]; nt["anchor"] = [xyz[0], xyz[1], xyz[2]]
            return nt
        except Exception:
            return None

    def _pick_place_once(self, goal, gi):
        """one pass of the pick-and-place chunk for the approached object: VLA grasp with class-specific prompts and retries, firm
        grip and lift, carry above the receptacle with the held-object offset removed, contact descent, release, retreat, and a
        perception check of the placement when more sub-goals follow.  Every stage can end the chunk with a typed exit."""
        rt, t = self.rt, self.target
        if not t or t.get("cur") != gi:
            raise Stop("error", "internal: no approached target for this sub-goal")
        self.target = None
        frame, fr = self._frame(), self._fr()
        phrase, noun, cls = t["phrase"], t["noun"], t["cls"]
        st = self.begin("pick_and_place", goal); st.update(held_class=cls)
        goals = L.all_goals(rt.lang())
        recv_phr = L.short_phrase(goal["object"]) if goal["object"] else ""
        rcls = L.recv_class(goal["object"]) if goal["kind"] != "push" else "stove"
        st["recv_class"] = rcls
        final = all((i in rt.done or i == gi or not goals[i]["chunk"]) for i in range(len(goals))) and not L.has_other_goal(rt.lang())
        st["final_subgoal"] = final
        if rcls in NO_PLACE:
            raise Stop("not_covered", f"placement into '{recv_phr}' is not covered: continue with the primitives")
        recv = t.get("recv") or self._receptacle(goal, rcls, self.recv_pixels); self.recv_pixels = None
        st["receptacle"] = {k: v for k, v in recv.items() if not k.startswith("_")}
        # -- pick ----------------------------------------------------------------------------------------------------------
        pk = F.PICK.get(cls, F.PICK["other"]); lift = pk["lift"]
        tail = (goal["subject"] or "")[len(phrase):].lower()
        elev = next((k for k in ELEVATED_PICK if k in tail), None)
        if elev is None:                                        # the planner's plain `instruction` ("put the black bowl on the
            clause_, fix_ = self._env_source_clause(noun)       # plate") drops the source qualifier ("on the cabinet"): take it
            if fix_ in ELEVATED_PICK:
                elev = fix_; st["elev_from_env_lang"] = clause_ # from the environment's own task language
        single = len(goals) == 1
        attempts = []
        if elev:
            ev = F.ELEVATED[elev]
            full = rt.lang() if single else f"pick up the {goal['subject']}"
            if ev.get("full_first"):
                attempts.append({"prompt": full, "max_chunks": ev["max_chunks"]})
            else:
                attempts.append({"prompt": f"pick up the {goal['subject']}", "max_chunks": ev["max_chunks"]})
                attempts.append({"prompt": full, "max_chunks": ev["retry_full"], "lower": 0.02})
            st["variant"].append(f"pick_elevated_{elev}")
        else:
            attempts.append({"prompt": pk["prompt"].format(phrase=phrase), "max_chunks": pk["max_chunks"]})
            for r in F.RETRY.get(cls, F.RETRY["*"]):
                attempts.append({**r, "prompt": r["prompt"].format(phrase=phrase), "lower": 0.02})
            if cls == "bowl":                                   # a bowl crowded by a drawer front: pitched side grasp [goal_swap_t3]
                hd = self._seg(prompt=F.DRAWER_OPEN["handles_prompt"])
                if hd is not None and np.hypot(hd["world_xyz"][0] - t["xyz"][0], hd["world_xyz"][1] - t["xyz"][1]) < 0.18:
                    sp = F.SIDE_PICK
                    attempts.insert(1, {"prompt": sp["prompt"].format(phrase=phrase), "max_chunks": sp["max_chunks"], "lift": sp["lift"], "pose": sp["pose"]})
        target = list(t["xyz"]); sig = None; loose = 0
        for cycle in range(2 + F.PLATE_LOOSE["max"]):            # cycle 0 = first pick; later cycles = re-pick after the object was lost at the lift (or set down loose)
          if cycle >= 1:
            st["variant"].append("repick_after_loss" if not loose or cycle > loose else "regrip_loose")
            if width(self.state()) < HOLD_HI:
                self.step("release")
            e = self.eef(); self.step("move_to", xyz=[e[0], e[1], e[2] + 0.06], gripper=-1, max_steps=30)
            above = [target[0], target[1], max(target[2] + F.PRE_DZ.get(cls, 0.11), fr["table"] + F.PRE_MIN_ABOVE_TABLE)]
            self.move(above, -1, max_steps=80)
            try:                                                 # the object may have moved: re-centre from the wrist
                ref = P.refine(self._map(cam="wrist"), self.eef(), self.eef()[2])
                if ref is not None and ref[2] <= P.REFINE_MAX_EXTENT and 0.01 < np.hypot(ref[0][0] - above[0], ref[0][1] - above[1]) <= 0.08:
                    target = [ref[0][0], ref[0][1], target[2]]
                    self.step("move_to", xyz=[target[0], target[1], above[2]], gripper=-1, max_steps=40)
            except Exception:
                pass
          if cls == "pot" and cycle == 0:                       # pots: scripted handle grasp first (SOURCES['held']: grasp the handle, not the body)
              sig = self._pot_handle_grasp(st, target, fr, phrase=phrase)
              if sig == "H":
                  attempts = []
          if cls == "tall" and "wine" in phrase and rcls in F.BOTTLE_GRASP.get("receptacles", ()) and cycle == 0 and F.BOTTLE_GRASP.get("enabled", True) and F.BOTTLE_GRASP.get("scripted", True):
              sig = self._bottle_shoulder_grasp(st, target, fr)
              if sig == "H":                                     # scripted pinch of the bottle's shoulder succeeded:
                  attempts = []                                  # skip the VLA attempts (they remain the fallback)
          for k, a in enumerate(attempts[:4]):
              if k > 0:
                  if width(self.state()) < HOLD_HI:
                      self.step("release")
                  try:                                           # a miss often nudges the object; re-centre from the wrist
                      e = self.eef(); self.step("move_to", xyz=[e[0], e[1], max(e[2], target[2] + 0.12)], gripper=-1, max_steps=30)
                      ref = P.refine(self._map(cam="wrist"), self.eef(), self.eef()[2])
                      if ref is not None and ref[2] <= P.REFINE_MAX_EXTENT and 0.008 < np.hypot(ref[0][0] - target[0], ref[0][1] - target[1]) <= 0.06:
                          st.setdefault("retry_recentre_cm", []).append(round(float(np.hypot(ref[0][0] - target[0], ref[0][1] - target[1])) * 100, 1))
                          target = [ref[0][0], ref[0][1], target[2]]
                  except Exception:
                      pass
                  side = rt.open_side(target) if a.get("open_side") else None
                  above = [target[0] + (side[0] if side else 0.0), target[1] + (side[1] if side else 0.0) + (a.get("rim_bias") or 0.0),
                           max(target[2] + F.PRE_DZ.get(cls, 0.11) - a.get("lower", 0.0), fr["table"] + F.PRE_MIN_ABOVE_TABLE - 0.02)]
                  if a.get("pose"):
                      po = a["pose"]; above[2] = fr["table"] + po["z_above_table"]
                      self.step("move_pose", xyz=above, target_pitch=po["pitch"], target_yaw=po["yaw"], gripper=-1, step_clip=po["step_clip"], max_steps=po["max_steps"])
                  else:
                      self.step("move_to", xyz=above, gripper=-1, max_steps=80)
                  st["variant"].append("retry_" + ("pitched_side" if a.get("pose") else "rim" if a.get("rim_bias") else "side" if side else "handle" if "handle" in a["prompt"] else "plain"))
              res, _ = self.step("pi0_pick", prompt=a["prompt"], max_chunks=a["max_chunks"], lift_thresh=a.get("lift", lift), gripper_closed_thresh=0.06)
              sig, info = self._signature(res, lift)
              if sig in ("H", "C") and width(self.state()) < F.MIN_GAP.get(cls, 0.0):
                  sig = "E"; info["too_narrow"] = True            # closed on a knob / cap, not the body (family.MIN_GAP)
              st["steps"][-1].update(sig=sig, **info)
              if sig == "H":
                  break
              if sig == "C":      # closed on something but no lift registered: firm, small trial lift (judge by the gap)
                  self.step("set_gripper", gripper=1, steps=5)
                  e = self.eef(); self.step("move_to", xyz=[e[0], e[1], e[2] + 0.05], gripper=1, max_steps=30)
                  w = width(self.state()); sig = "H" if max(HOLD_LO, F.MIN_GAP.get(cls, 0.0)) < w < HOLD_HI else "E"
                  st["steps"][-1]["sig_after_trial_lift"] = sig
                  if sig == "H":
                      break
              if self._gone(t):
                  sig = "D"; break

          if sig != "H" and cls == "pot" and "pot_handle_grasp" not in st["variant"]:
              sig = self._pot_handle_grasp(st, target, fr, phrase=phrase)
          if sig != "H":
              break                                              # delivered (D) or nothing held: no lift to try
          # -- firm grip + lift; a loss here starts the re-pick cycle ---------------------------------------------------
          self.step("set_gripper", gripper=1, steps=pk["firm"])
          cz = self._carry_z(rcls, cls)
          if cls == "pot":                                       # the pot hangs POT_HANG below the eef: clear a pot already standing on the
              cz = max(cz, fr["table"] + F.POT_HANG + 0.22)      # stove (top ~ table + 0.18) during the lateral carry
          if cls == "box" and "book" in phrase:
              cz = max(cz, fr["table"] + F.BOOK_HANG + 0.17)
          if st.get("bottle_hang") and recv.get("_xyz") is not None:   # a neck-held bottle hangs below the eef: raise the carry so its
              cz = max(cz, float(recv["_xyz"][2]) + st["bottle_hang"] + F.BOTTLE_GRASP["carry_clear"], fr["table"] + st["bottle_hang"] + F.BOTTLE_GRASP["carry_clear_table"])   # bottom clears the receptacle and the table
              st["carry_z_hang"] = round(cz, 3)
          e = self.eef(); cz = max(cz, e[2])
          if fr["zmax"]:
              cz = min(cz, fr["zmax"])
          st["carry_z"] = round(cz, 3)
          self.step("move_to", xyz=[e[0], e[1], cz], gripper=1, max_steps=60, step_clip=F.LOADED_CLIP.get(cls, F.LOADED_CLIP["other"]))
          if self.holding():
              w_ = width(self.state())
              if cls == "plate" and PLATE_REGRIP and w_ > F.PLATE_LOOSE["gap"] and loose < F.PLATE_LOOSE["max"]:   # a plate held with
                  loose += 1; st.setdefault("loose_regrip", []).append(round(w_, 4))                            # a wide gap is tilted and
                  self.step("move_to", xyz=[e[0], e[1], target[2] + F.PLATE_LOOSE["setdown_dz"]], gripper=1, max_steps=60,   # creeps out in the carry:
                            step_clip=F.LOADED_CLIP.get(cls, F.LOADED_CLIP["other"]))                              # set it down and re-pick
                  self.step("release")
                  continue
              break
          sig = "L"; st["steps"][-1]["lost_at_lift"] = True
        if sig == "D":
            st["variant"].append("delivered")
            if width(self.state()) < HOLD_HI:
                self.step("release")
            e = self.eef(); self.step("move_to", xyz=[e[0], e[1], e[2] + 0.065], gripper=-1, max_steps=30, step_clip=F.DESCENT_CLIP[frame])
            e = self.eef(); d = np.asarray(t["anchor"][:2]) - np.asarray(e[:2]); nn = float(np.linalg.norm(d)) or 1.0
            self.step("move_to", xyz=[e[0] + 0.10 * d[0] / nn, e[1] + 0.10 * d[1] / nn, max(e[2], self._carry_z(rcls, cls))], gripper=-1, max_steps=40)
            rt.done.append(gi); rt.placed.append({"goal": gi, "xyz": list(recv["_xyz"]), "recv": recv_phr, "kind": goal["kind"]})
            if final:
                raise Stop("delivered_unverified", "Pi0 carried the object away from where it stood and let go; the gripper is clear. Look at the returned "
                                                   "images: if the object is in/on the receptacle the task should have terminated; otherwise re-perceive and continue")
            return
        if sig == "L":
            raise Stop("lost_at_lift", "the object slipped out of the gripper during the lift (twice); state and images are from that point - re-perceive and continue")
        if sig != "H":
            raise Stop("grasp_failed", f"{len(attempts[:4])} pick attempts, nothing held (last result {sig}); state and images are from that point - re-perceive and continue")
        # -- carry (the lift to carry z was done in the pick cycle) --------------------------------------------------------------
        clip = F.LOADED_CLIP.get(cls, F.LOADED_CLIP["other"]); cz = self.eef()[2]
        if "retry_pitched_side" in st["variant"]:
            e = self.eef()                                 # wrist at carry height before the carry so the descent seats it flat
            self.step("move_pose", xyz=[e[0], e[1], cz], target_pitch=0.0, target_yaw=F.SIDE_PICK["pose"]["yaw"], gripper=1, step_clip=0.006, max_steps=150)
            st["variant"].append("level_after_side")
            if not self.holding():
                raise Stop("lost_in_carry", "the object slipped out of the gripper while the wrist was levelled after the side grasp; re-perceive and continue")
        e = self.eef()
        geo = rt.centroid_near(e, 0.10, e[2] - 0.08, e[2])
        off = [0.0, 0.0]
        if geo is not None and np.hypot(geo[0][0] - e[0], geo[0][1] - e[1]) < 0.15:
            off = [geo[0][0] - e[0], geo[0][1] - e[1]]
        elif cls == "bowl":
            off = [0.0, -F.BOWL_Y_OFFSET]                      # a rim-held bowl hangs beside the gripper (family.BOWL_Y_OFFSET)
        if cls == "box" and ((rcls in ("bowl", "plate") and goal["kind"] == "place") or goal["kind"] == "push") and BOX_CLIP:
            n_ = float(np.hypot(off[0], off[1]))                                                # a pinched box sits at the gripper centre: cap the offset estimate (family.BOX_PINCH_MAX)
            if n_ > F.BOX_PINCH_MAX:
                st["held_offset_raw"] = _round4(off); off = [off[0] * F.BOX_PINCH_MAX / n_, off[1] * F.BOX_PINCH_MAX / n_]
        if "pan" in phrase.lower() and rcls == "stove":
            try:                                                    # frying pan held by its handle: estimate the pan body centre from the
                e = self.eef(); P_ = self.rt.world_points()         # point cloud and aim the body (not the hand) at the burner (family.PAN_PLACE)
                rx_ = np.asarray(recv["_xyz"][:2]); an_ = np.asarray(t["anchor"][:2])
                m_ = (np.hypot(P_[:, 0] - e[0], P_[:, 1] - e[1]) > 0.08) & (np.hypot(P_[:, 0] - e[0], P_[:, 1] - e[1]) < 0.30) & (P_[:, 2] > e[2] - 0.12) & (P_[:, 2] < e[2] + 0.02)
                bc = P_[m_][:, :2].mean(0) if int(m_.sum()) > 150 else None
                if bc is None:
                    v0 = an_ - np.asarray(e[:2]); bc = an_ + (v0 / (np.linalg.norm(v0) or 1.0)) * F.PAN_PLACE.get("anchor_to_body", 0.05)
                    st["pan_body_from"] = "anchor"
                if True:
                    v_ = bc - np.asarray(e[:2]); d_h = float(np.linalg.norm(v_)); u_ = v_ / (d_h or 1.0)
                    pan_ = F.PAN_PLACE; off_r = d_h - pan_["origin_from_body"] - pan_["origin_past_burner"]
                    st["pan_place"] = {"body_centre": _round4(bc.tolist()), "d_h": round(d_h, 3), "off_before": _round4(off), "off_after": _round4((u_ * off_r).tolist())}
                    off = (u_ * off_r).tolist()
            except Exception as ex:
                st["pan_place_error"] = str(ex)[:60]
        st["held_offset_xy"] = _round4(off)
        if rcls == "microwave":
            return self._microwave_insert(goal, gi, st, recv, off, phrase, final)
        rxyz = recv["_xyz"]
        if goal["kind"] == "push":
            return self.push_front(goal, gi, st, recv, off)
        if rcls == "stove" and getattr(self, "_knob_cache", None) is not None:
            kx = list(self._knob_cache["world_xyz"])                              # keep the pot clear of the knob, which is turned afterwards:
            v = np.asarray(rxyz[:2]) - np.asarray(kx[:2]); nv = float(np.linalg.norm(v)) or 1.0
            rxyz = [rxyz[0] + 0.035 * v[0] / nv, rxyz[1] + 0.035 * v[1] / nv, rxyz[2]]          # place it 3.5 cm away from the knob
            st["stove_away_from_knob"] = _round4(rxyz)
        tgt = [rxyz[0] - off[0], rxyz[1] - off[1], cz]
        self.move(tgt, 1, max_steps=80, step_clip=clip)
        if not self.holding():
            raise Stop("lost_in_carry", "the object slipped out of the gripper during the carry; state and images are from that point - re-perceive and continue")
        e = self.eef()
        if np.hypot(e[0] - tgt[0], e[1] - tgt[1]) > 0.03:        # the arm stalled at its reach limit: retry with a pitched wrist, then give up
            st["variant"].append("reach_pitch")
            self.step("move_pose", xyz=tgt, target_pitch=F.REACH_PITCH, gripper=1, step_clip=0.006, max_steps=200)
            if not self.holding():
                raise Stop("lost_in_carry", "the object slipped out of the gripper during the pitched reach; re-perceive and continue")
            e = self.eef()
        if np.hypot(e[0] - tgt[0], e[1] - tgt[1]) > 0.03:
            raise Stop("carry_stalled", f"the carry stopped {np.hypot(e[0] - tgt[0], e[1] - tgt[1]) * 100:.0f} cm short of the point above the receptacle "
                                        "(arm reach); the object is still held - continue with the primitives from this state")
        if rcls == "drawer" or cls in ("bowl", "pot"):
            try:
                rs = self._seg(prompt=phrase)                   # over the receptacle, re-measure the held object by NAME and
                hx = list(rs["world_xyz"]) if rs is not None else None   # re-centre the hover on it
                if hx is not None and np.hypot(hx[0] - e[0], hx[1] - e[1]) < 0.12 and hx[2] > e[2] - 0.15:
                    off2 = [hx[0] - e[0], hx[1] - e[1]]; st["held_offset_seg"] = _round4(off2)
                    tgt = [rxyz[0] - off2[0], rxyz[1] - off2[1], cz]; off = off2
                    self.move(tgt, 1, max_steps=60, step_clip=clip)
                    if not self.holding():
                        raise Stop("lost_in_carry", "the object slipped out of the gripper while the hover was re-centred; re-perceive and continue")
                else:
                    st["held_offset_seg"] = None
            except Stop:
                raise
            except Exception as ex:
                st["held_offset_seg_error"] = str(ex)[:80]
        if cls == "cup" and CUP_CENTRE and float(np.hypot(off[0], off[1])) > 1e-6:
            try:
                x_, y_, z_, w_ = [float(v) for v in self.state().get("robot0_eef_quat")]
                ax = np.array([2 * (x_ * y_ - z_ * w_), 1 - 2 * (x_ * x_ + z_ * z_)]); ax = ax / (np.linalg.norm(ax) or 1.0)
                av = np.array(off, dtype=float); along = float(av @ ax); st["held_offset_agent"] = _round4(off)
                if abs(along) > F.CUP_HANDLE_ALONG:
                    off2 = (ax * along).tolist(); st["held_offset_rule"] = "handle: closing axis"
                else:
                    cam = self._cam_xy(); ch = cam - (np.array(e[:2]) + av); ch = ch / (np.linalg.norm(ch) or 1.0)
                    off2 = (av - F.CUP_VIEW_BIAS * ch).tolist(); st["held_offset_rule"] = "rim: camera-side bias removed"
                st["held_offset_cup"] = _round4(off2)
                tgt = [rxyz[0] - off2[0], rxyz[1] - off2[1], cz]; off = off2
                self.move(tgt, 1, max_steps=60, step_clip=clip)
                if not self.holding():
                    raise Stop("lost_in_carry", "the object slipped out of the gripper while the hover was re-centred; re-perceive and continue")
            except Stop:
                raise
            except Exception as ex:
                st["held_offset_cup_error"] = str(ex)[:80]
        if rcls == "drawer" and F.DRAWER_PLACE.get("yaw_align") and getattr(self, "_drawer_floor", None) is not None:
            try:
                u_ = self._drawer_axis(self._drawer_floor, fr)
                def _cax():
                    x_, y_, z_, w_ = [float(v) for v in self.state().get("robot0_eef_quat")]
                    c_ = np.array([2 * (x_ * y_ - z_ * w_), 1 - 2 * (x_ * x_ + z_ * z_)]); return c_ / (float(np.linalg.norm(c_)) or 1.0)
                cax = _cax()
                if u_ is not None and abs(float(cax @ u_)) > F.DRAWER_PLACE["align_cos"]:
                    psi_now = float(np.arctan2(-cax[0], cax[1])); v_ = np.array([-u_[1], u_[0]])
                    cands = [float(np.arctan2(-v_[0], v_[1])), float(np.arctan2(v_[0], -v_[1]))]
                    psi = min(cands, key=lambda p_: abs(((p_ - psi_now + np.pi) % (2 * np.pi)) - np.pi))
                    e = self.eef(); self.step("move_pose", xyz=[e[0], e[1], cz], target_pitch=0.0, target_yaw=psi, gripper=1, step_clip=F.DRAWER_PLACE["turn_clip"], max_steps=160)
                    cax2 = _cax(); d_ = float(np.arctan2(cax[0] * cax2[1] - cax[1] * cax2[0], float(cax @ cax2)))   # measured rotation of the closing axis
                    R_ = np.array([[np.cos(d_), -np.sin(d_)], [np.sin(d_), np.cos(d_)]]); off2 = (R_ @ np.array(off, dtype=float)).tolist()
                    st["drawer_yaw_align"] = {"closing_axis": _round4(cax.tolist()), "after": _round4(cax2.tolist()), "slide_axis": _round4(u_.tolist()), "yaw_cmd": round(psi, 3), "turned_deg": round(np.degrees(d_), 1), "off_before": _round4(off), "off_after": _round4(off2)}
                    off = off2; tgt = [rxyz[0] - off[0], rxyz[1] - off[1], cz]
                    self.move(tgt, 1, max_steps=60, step_clip=clip)
                    if not self.holding():
                        raise Stop("lost_in_carry", "the object slipped out while the wrist was turned to enter the drawer; re-perceive and continue")
            except Stop:
                raise
            except Exception as ex:
                st["drawer_yaw_align_error"] = str(ex)[:80]
        # -- place ---------------------------------------------------------------------------------------------------------------
        if not (0.0005 < width(self.state()) < HOLD_HI):
            st["lost_width"] = round(width(self.state()), 4)   # nothing is held any more (an empty closed gripper reads 0.000)
            raise Stop("lost_in_carry", "the object is no longer in the gripper (it fell during the carry): look at the images, re-perceive and call approach again")
        if frame == "OBJECT" and cls == "tall":
            st["variant"].append("no_descend")
            self.step("release", max_steps=20); low = self.eef()
        else:
            st["variant"].append("contact_descent")
            low_stop = max(rxyz[2] + 0.03, fr["floor"] or -9.0)
            dclip = F.CADDY["descend_clip"] if rcls == "caddy" else F.DESCENT_CLIP[frame]
            for _k in range(24):
                e = self.eef()
                if e[2] <= low_stop + 0.005:
                    break
                z = max(e[2] - 0.03, low_stop)
                self.step("move_to", xyz=[tgt[0], tgt[1], z], gripper=1, max_steps=8, step_clip=dclip)
                if not self.holding():
                    if rcls in ("drawer", "basket") and self.eef()[2] - rxyz[2] < F.DROP_NEAR_FLOOR:
                        st["variant"].append("dropped_near_floor"); st["drop_dz"] = round(self.eef()[2] - rxyz[2], 3)   # dropped just above the floor of the
                        st["stall_z"] = round(self.eef()[2], 4); break                                                 # drawer / basket: that is a placement
                    raise Stop("lost_in_descent", "the object left the gripper while it was lowered; state and images are from that point - re-perceive and continue")
                if e[2] - self.eef()[2] < 0.01:
                    st["stall_z"] = round(self.eef()[2], 4); break
            for _try in range(F.SECOND_ITEM_RESTACK_TRIES):
                if not (rcls == "basket" and recv.get("second_item_from") and st.get("stall_z") and st["stall_z"] - rxyz[2] > F.SECOND_ITEM_STALL_DZ and self.holding()):
                    break
                st["variant"].append("second_item_restack")
                e = self.eef(); self.step("move_to", xyz=[e[0], e[1], e[2] + 0.04], gripper=1, max_steps=20, step_clip=dclip)   # the second item stalled on top of the first (or on the back wall): lift and shift
                f_ = recv.get("_first_xy"); near_first = f_ is not None and float(np.hypot(tgt[0] - f_[0], tgt[1] - f_[1])) < 0.065
                dx_ = -0.025 if near_first else 0.025
                tgt = [tgt[0] + dx_, tgt[1], tgt[2]]; st.setdefault("restack_tgt", []).append(_round4(tgt)); st.setdefault("restack_dir", []).append("away from first" if near_first else "toward centre")
                self.step("move_to", xyz=[tgt[0], tgt[1], self.eef()[2]], gripper=1, max_steps=30, step_clip=dclip); st.pop("stall_z", None)
                for _k in range(24):
                    e = self.eef()
                    if e[2] <= low_stop + 0.005:
                        break
                    z = max(e[2] - 0.03, low_stop)
                    self.step("move_to", xyz=[tgt[0], tgt[1], z], gripper=1, max_steps=8, step_clip=dclip)
                    if not self.holding():
                        if self.eef()[2] - rxyz[2] < F.DROP_NEAR_FLOOR:   # dropped just above the floor = placed
                            st["variant"].append("dropped_near_floor"); st["stall_z"] = round(self.eef()[2], 4); break
                        raise Stop("lost_in_descent", "the object left the gripper while it was lowered; state and images are from that point - re-perceive and continue")
                    if e[2] - self.eef()[2] < 0.01:
                        st["stall_z"] = round(self.eef()[2], 4); break
                st.setdefault("restack_stall_z", []).append(st.get("stall_z"))
            n_pots = len([g for g in L.all_goals(rt.lang()) if g["kind"] == "place" and L.obj_class(L.short_phrase(g["subject"])) == "pot"])
            if cls == "pot" and n_pots >= 2:
                e = self.eef(); zp = max(e[2] - 0.035, fr["table"] + 0.11)   # with two pots, press the pot flat onto the surface while it is still held [10_swap_t8]
                st["variant"].append("pot_press_flat")
                self.step("move_pose", xyz=[tgt[0], tgt[1], zp], target_pitch=0.15, gripper=1, step_clip=0.003, max_steps=120)
            held = (lambda: 0.0005 < width(self.state()) < HOLD_HI)     # a bowl held by its thin rim reads 0.001; an empty closed gripper 0.000
            if rcls == "drawer" and self.eef()[2] - rxyz[2] > 0.13:   # the descent stalled high: the object rests on the drawer WALL, not the
                st["variant"].append("drawer_seat_search")             # floor.  Probe sideways for the floor [probe-container-floor-by-stall-height],
                fl = getattr(self, "_drawer_floor", None)              # first along the cavity's narrow direction
                narrow = 1 if (fl is not None and fl[5] < fl[4]) else 0
                for ax_, sh in ((narrow, -0.02), (narrow, 0.02), (narrow, -0.04), (narrow, 0.04), (1 - narrow, -0.02), (1 - narrow, 0.02)):
                    e = self.eef(); self.step("move_to", xyz=[e[0], e[1], e[2] + 0.04], gripper=1, max_steps=20, step_clip=dclip)
                    wp = [tgt[0], tgt[1], self.eef()[2]]; wp[ax_] += sh
                    self.step("move_to", xyz=wp, gripper=1, max_steps=30, step_clip=dclip)
                    for _k in range(12):
                        e = self.eef(); z = max(e[2] - 0.03, low_stop)
                        self.step("move_to", xyz=[wp[0], wp[1], z], gripper=1, max_steps=8, step_clip=dclip)
                        if not held() or e[2] - self.eef()[2] < 0.01 or self.eef()[2] <= low_stop + 0.005:
                            break
                    st.setdefault("seat_probe", []).append([ax_, round(sh, 3), round(self.eef()[2], 4)])
                    if not held() or self.eef()[2] - rxyz[2] <= 0.13:
                        break
            if rcls == "drawer" and held() and 0.05 < self.eef()[2] - rxyz[2] <= 0.13:   # [10_swap_t3] in the cavity but stalled high
                st["variant"].append("drawer_seat_level")                               # as the wrist tilts near the cabinet: LEVEL the wrist
                e = self.eef(); zl = max(rxyz[2] + 0.04, low_stop)                      # (move_pose, pitch 0) and seat the bowl LOW on the floor;
                self.step("move_pose", xyz=[e[0], e[1], zl], target_pitch=0.0, gripper=1, step_clip=0.015, max_steps=120)   # a bowl released
                st["seat_level_z"] = round(self.eef()[2], 4)                            # 2 cm high perches and jams the close
            if cls == "cup":                                   # staged opening [10_swap_t4]
                st["variant"].append("staged_open")
                for n in F.STAGED_OPEN:
                    self.step("set_gripper", gripper=-1, steps=n)
            self.step("release", max_steps=20)
            low = self.eef()
        self.step("move_to", xyz=[low[0], low[1], low[2] + 0.065], gripper=-1, max_steps=30, step_clip=F.DESCENT_CLIP[frame])
        rz = max(cz, F.CADDY["retreat_z"]) if rcls == "caddy" else cz
        self.step("move_to", xyz=[low[0], low[1], rz], gripper=-1, max_steps=60)
        src = np.asarray(t["anchor"][:2]); d = src - np.asarray(low[:2]); nn = float(np.linalg.norm(d)) or 1.0
        self.step("move_to", xyz=[low[0] + 0.10 * d[0] / nn, low[1] + 0.10 * d[1] / nn, rz], gripper=-1, max_steps=40)
        rt.done.append(gi); rt.placed.append({"goal": gi, "xyz": [low[0] + off[0], low[1] + off[1], low[2]], "recv": recv_phr, "floor_z": low[2], "kind": goal["kind"], "pair_axis": recv.get("_pair_axis"), "recv_xyz": recv.get("_recv_centre")})
        if not final:
            ok, chk = self._verify_placed(phrase, recv, rcls, low, t)
            st["placed_check"] = chk
            if ok:
                st["result"] = "placed_subgoal"
                return
            rt.placed[-1]["unverified"] = True
            nxt = self._next_goal(goals); nxt_s = goals[nxt]["subject"] if nxt is not None else None
            self.stage["next"] = {"action": "approach", "object": nxt_s, "or_redo": goal["subject"]}
            raise Stop("subgoal_unverified", f"the {phrase} was released at the {recv_phr} but the chunk could not confirm it is {goal['predicate']} it "
                                             f"({chk.get('why')}). Look at the returned images: if the {phrase} IS correctly placed, call approach with pixels "
                                             f"on '{nxt_s}' (prompt = '{nxt_s}') to continue; if it is not, call approach with pixels on the {phrase} "
                                             f"(prompt = '{goal['subject']}') to redo it")
        # -- settle (SOURCES['settle']): last sub-goal released but the task did not terminate; a short low VLA pick seats the
        # object.  Only for placements ON a surface ---------------------------------------------------------------------------
        if goal["predicate"] == "on" or rcls in ("plate", "stove", "bowl"):
            st["variant"].append("settle")
            self.step("move_to", xyz=[low[0], low[1], low[2] + 0.02], gripper=-1, max_steps=60)
            self.step("pi0_pick", prompt=f"pick up the {phrase}", max_chunks=F.SETTLE["pi0_pick"]["max_chunks"], lift_thresh=F.SETTLE["pi0_pick"]["lift"], gripper_closed_thresh=0.06)
            if width(self.state()) < HOLD_HI:
                self.step("release")
            self.step("pi0_doubled", prompt=f"put the {phrase} {goal['predicate']} the {recv_phr}", max_chunks=F.SETTLE["pi0_doubled"]["max_chunks"])
        raise Stop("placed_not_terminated", "the object was carried to the receptacle and released but the task did not terminate; state and images are from that point - re-perceive and continue")

    def _verify_placed(self, phrase, recv, rcls, low, t):
        """after a NON-final placement: is the released object inside / on the receptacle?  Perception only -> (ok, info).
        Two independent witnesses, either one suffices: (1) text segmentation of the object lands near the receptacle centre at a
        plausible height; (2) the object's original spot is empty (occupancy drop) AND the release point now holds something
        above the receptacle surface.  Neither -> not ok (hand-off to the planner).  A text mask that lands far away is ignored
        when (2) holds: SAM3 then usually picked a look-alike still on the table."""
        info = {}
        rx, ry, rz = recv["_xyz"][0], recv["_xyz"][1], recv["_xyz"][2]
        r_ok = {"basket": 0.11, "plate": 0.09, "bowl": 0.07, "stove": 0.09, "cabinet": 0.14, "drawer": 0.14}.get(rcls, 0.10)
        z_ok = (-0.05, 0.16) if rcls in ("basket", "drawer") else (-0.06, 0.14)
        seg_ok = None
        try:
            r = self._seg(prompt=phrase)
            if r is not None:
                fp = self._footprint(r); xyz = list(r["world_xyz"])
                cx, cy = (fp[0], fp[1]) if fp is not None else (xyz[0], xyz[1])
                d = float(np.hypot(cx - rx, cy - ry)); dz = float(xyz[2] - rz)
                info.update(seg_d_cm=round(d * 100, 1), seg_dz_cm=round(dz * 100, 1), seg_score=round(float(r.get("score") or 0), 3))
                seg_ok = (d <= r_ok) and (z_ok[0] <= dz <= z_ok[1])
            else:
                info["seg"] = "not found"
        except Exception as ex:
            info["seg"] = f"error {str(ex)[:50]}"
        if seg_ok:
            info["witness"] = "segmentation"; return True, info
        try:
            W = self._map(); gone = self._gone(t)
            occ = P.occupancy(W, [low[0], low[1]])
            info.update(source_gone=bool(gone), occ_at_release=int(occ) if occ is not None else None)
            if gone and occ is not None and occ >= 80 and float(np.hypot(low[0] - rx, low[1] - ry)) <= r_ok + 0.04:
                info["witness"] = "source empty + release point occupied"; return True, info
        except Exception as ex:
            info["geo"] = f"error {str(ex)[:50]}"
        info["why"] = ("its text mask is %s cm from the %s centre" % (info.get("seg_d_cm"), rcls)) if seg_ok is False else "it could not be segmented after the release"
        info["why"] += " and the geometric witness did not confirm it"
        return False, info

    # ---- microwave: side insertion through the open door, then the hinged door [task-family card 10_task_t9].  The geometry
    # comes from the point cloud; the heights and pitches are the card's bands ---------------------------------------------
    _microwave = None                               # cached microwave geometry of this episode (set by _microwave_geometry)

    def _microwave_geometry(self, fr):
        """body box, opening face, hinge and free edge of the OPEN door, from the agentview point cloud + the door mask ->
        dict(face, n, t, inside, outside, hinge, edge, door_dir, door_out, body_box) or None.  All in world metres."""
        try:
            tab = fr["table"]
            dr = self._seg(prompt="the microwave door") or self._seg(prompt="the open door of the microwave")
            if dr is None:
                return None
            W = self._map(); H, Wd = W.shape[:2]; x1, y1, x2, y2 = [int(round(float(v))) for v in dr["box"]]
            x1, y1, x2, y2 = max(0, x1), max(0, y1), min(Wd - 1, x2), min(H - 1, y2)
            D = W[y1:y2 + 1, x1:x2 + 1].reshape(-1, 3); D = D[np.isfinite(D).all(1)]
            dm = np.asarray(dr["world_xyz"], float)
            D = D[(np.hypot(D[:, 0] - dm[0], D[:, 1] - dm[1]) < 0.35) & (D[:, 2] > tab + 0.03) & (D[:, 2] < tab + 0.40)]
            if len(D) < 300:
                return None
            # door line (PCA of its xy), ends = 3rd / 97th percentile along the axis
            c = D[:, :2].mean(0); U, S, Vt = np.linalg.svd(D[:, :2] - c, full_matrices=False); d = Vt[0]
            proj = (D[:, :2] - c) @ d; lo, hi = np.percentile(proj, 3), np.percentile(proj, 97)
            e1, e2 = c + d * lo, c + d * hi
            # body: the connected cluster of TALL points (above mug height) next to the door, excluding the door line itself
            A = self.rt.world_points(); A = A[(np.hypot(A[:, 0] - c[0], A[:, 1] - c[1]) < 0.50) & (A[:, 2] > tab + 0.14) & (A[:, 2] < tab + 0.45)]
            # drop the door itself: everything within 0.10 m of the door SEGMENT (its frame is 8-12 cm thick in the point cloud)
            along = np.clip((A[:, :2] - c) @ d, lo, hi); foot = c + np.outer(along, d)
            A = A[np.hypot(A[:, 0] - foot[:, 0], A[:, 1] - foot[:, 1]) > 0.10]
            if len(A) < 300:
                return None
            cell = 0.04; keys = np.round(A[:, :2] / cell).astype(int); uniq, cnt = np.unique(keys, axis=0, return_counts=True)
            occ = {tuple(k): int(v) for k, v in zip(uniq, cnt) if v >= 15}
            if not occ:
                return None
            # connected components (8-neighbourhood); the body = the heaviest component that touches a door end (< 0.15 m)
            ends = [e1, e2]; seen = set(); comps = []
            for s0 in occ:
                if s0 in seen:
                    continue
                comp, front = {s0}, [s0]; seen.add(s0)
                while front:
                    k = front.pop()
                    for dx in (-1, 0, 1):
                        for dy in (-1, 0, 1):
                            nb = (k[0] + dx, k[1] + dy)
                            if nb in occ and nb not in seen:
                                seen.add(nb); comp.add(nb); front.append(nb)
                touch = min(np.hypot(k[0] * cell - e[0], k[1] * cell - e[1]) for k in comp for e in ends)
                comps.append((sum(occ[k] for k in comp), touch, comp))
            cand = [cc for cc in comps if cc[1] < 0.15]
            if not cand:
                return None
            comp = max(cand, key=lambda cc: cc[0])[2]
            inb = np.array([tuple(k) in comp for k in keys]); B = A[inb]
            if len(B) < 300:
                return None
            bx1, bx2 = np.percentile(B[:, 0], 2), np.percentile(B[:, 0], 98); by1, by2 = np.percentile(B[:, 1], 2), np.percentile(B[:, 1], 98)
            bc = np.asarray([(bx1 + bx2) / 2, (by1 + by2) / 2]); ztop = float(np.percentile(B[:, 2], 95))
            hinge, edge = (e1, e2) if np.linalg.norm(e1 - bc) < np.linalg.norm(e2 - bc) else (e2, e1)
            door_dir = (edge - hinge) / (np.linalg.norm(edge - hinge) or 1.0)
            # the opening face: of the two body sides meeting at the hinge corner, the one PERPENDICULAR to the open door (the open
            # door lies along the adjacent side's extension; closed, it covers the opening)
            sides = {(-1.0, 0.0): abs(hinge[0] - bx1), (1.0, 0.0): abs(hinge[0] - bx2), (0.0, -1.0): abs(hinge[1] - by1), (0.0, 1.0): abs(hinge[1] - by2)}
            near_sides = sorted(sides, key=sides.get)[:2]
            n = np.asarray(min(near_sides, key=lambda k: abs(np.asarray([-k[1], k[0]]) @ door_dir)))   # side direction ⟂ door_dir
            face = np.asarray([bx1 if n[0] < 0 else bx2 if n[0] > 0 else bc[0], by1 if n[1] < 0 else by2 if n[1] > 0 else bc[1]])
            t = np.asarray([-n[1], n[0]])                                   # along the face; point it AWAY from the hinge side
            if (hinge - face) @ t > 0:
                t = -t
            door_out = np.asarray([-door_dir[1], door_dir[0]])              # exterior face of the open door: away from the body
            if (c - bc) @ door_out < 0:
                door_out = -door_out
            # entry lane = centre of the OPENING, not of the body: the closed door covers exactly the opening, so the opening's centre
            # lies half a door length from the hinge along the face
            lane = float((hinge - face) @ t) + 0.5 * float(np.linalg.norm(edge - hinge))
            try:                                                            # clamp against the frame block on the far side of the opening, when visible
                Q = self.rt.world_points(); Q = Q[(Q[:, 2] > tab + 0.03) & (Q[:, 2] < tab + 0.16)]
                al = (Q[:, :2] - face) @ t; dp = (Q[:, :2] - face) @ (-n)
                blk = [b for b in np.arange(lane + 0.04, lane + 0.20, 0.02) if ((al >= b) & (al < b + 0.02)).sum() >= 200 and np.percentile(dp[(al >= b) & (al < b + 0.02)], 5) > -0.015 and np.percentile(dp[(al >= b) & (al < b + 0.02)], 5) < 0.015]
                if blk:
                    lane = min(lane, float(blk[0]) - 0.07); self._microwave_block = float(blk[0])
            except Exception:
                pass
            inside = face + n * (-0.09) + t * lane; outside = face + n * 0.16 + t * lane
            g = dict(face=[float(face[0]), float(face[1]), tab], n=n.tolist(), t=t.tolist(), inside=[float(inside[0]), float(inside[1]), tab + 0.12],
                     outside=[float(outside[0]), float(outside[1]), tab + 0.12], hinge=[float(hinge[0]), float(hinge[1]), tab], edge=[float(edge[0]), float(edge[1]), tab],
                     door_dir=door_dir.tolist(), door_out=door_out.tolist(), body_box=[float(bx1), float(by1), float(bx2), float(by2)], body_top=ztop,
                     door_len=float(np.linalg.norm(edge - hinge)), door_score=round(float(dr.get("score") or 0), 3), lane=round(lane, 3), block_t=getattr(self, "_microwave_block", None))
            self._microwave = g
            return g
        except Exception as ex:
            self.stage and self.stage.setdefault("mw_error", str(ex)[:100])
            return None

    def _door_line(self, fr, hinge_ref):
        """re-fit the door panel line from the current agentview cloud -> (hinge_xy, edge_xy, door_dir) or None; the hinge end is the
        end nearest the reference hinge (perception-only closure check)."""
        try:
            dr = self._seg(prompt="the microwave door") or self._seg(prompt="the open door of the microwave")
            if dr is None:
                return None
            W = self._map(); H, Wd = W.shape[:2]; x1, y1, x2, y2 = [int(round(float(v))) for v in dr["box"]]
            x1, y1, x2, y2 = max(0, x1), max(0, y1), min(Wd - 1, x2), min(H - 1, y2)
            D = W[y1:y2 + 1, x1:x2 + 1].reshape(-1, 3); D = D[np.isfinite(D).all(1)]
            dm = np.asarray(dr["world_xyz"], float); tab = fr["table"]
            D = D[(np.hypot(D[:, 0] - dm[0], D[:, 1] - dm[1]) < 0.35) & (D[:, 2] > tab + 0.03) & (D[:, 2] < tab + 0.40)]
            if len(D) < 300:
                return None
            c = D[:, :2].mean(0); U, S, Vt = np.linalg.svd(D[:, :2] - c, full_matrices=False); d = Vt[0]
            proj = (D[:, :2] - c) @ d; e1, e2 = c + d * np.percentile(proj, 3), c + d * np.percentile(proj, 97)
            h = np.asarray(hinge_ref[:2]); hinge, edge = (e1, e2) if np.linalg.norm(e1 - h) < np.linalg.norm(e2 - h) else (e2, e1)
            dd = (edge - hinge) / (np.linalg.norm(edge - hinge) or 1.0)
            return hinge, edge, dd
        except Exception:
            return None

    def _microwave_insert(self, goal, gi, st, recv, off, phrase, final):
        """held mug -> through the open door into the cavity [task record of 10_task_t9]:
        supported carry at eef z ~ table + 0.125 along a lane to the door plane with the wrist
        yawed ~0.77 rad off the insertion direction, then a pitch ladder 0.3 -> 0.5 -> 0.8 -> 1.3 while advancing 7-8 cm per rung
        and lifting ~3 cm, release, pivot to pitch 1.55 to free the rim, neutralise 1.2 -> 0.8 -> 0.4, retreat up and out.  All
        positions are relative to the opening face found by _microwave_geometry."""
        rt, fr = self.rt, self._fr(); mw = self._microwave or self._microwave_geometry(fr)
        if mw is None:
            raise Stop("receptacle_rejected", "the microwave geometry was lost: continue with the primitives")
        st["variant"].append("microwave_insert"); st["microwave"] = {k: v for k, v in mw.items() if k in ("face", "n", "t", "inside", "outside", "hinge", "edge", "door_len", "door_score")}
        n = np.asarray(mw["n"]); din = -n; t = np.asarray(mw["t"]); face = np.asarray(mw["face"][:2]); tab = fr["table"]
        lane = float(np.asarray(mw["inside"][:2]) @ t - face @ t)                # lateral lane shift chosen by the geometry
        yaw = float(np.arctan2(din[1], din[0]) - 0.77)                             # wrist yawed 0.77 rad off the insertion direction
        yaw = float((yaw + np.pi) % (2 * np.pi) - np.pi)
        off = [0.0, 0.0]                                                          # no hang-offset compensation here: the mug hangs under
        def P(d_in, z, lat=lane):                                                 # the fingers, and the targets are end-effector points:
            q = face + din * d_in + t * lat                                       # d_in metres past the opening face, on the entry lane
            return [float(q[0] - off[0]), float(q[1] - off[1]), z]
        zc = tab + 0.125
        e = self.eef(); self.move([P(-0.30, zc)[0], P(-0.30, zc)[1], max(e[2], tab + 0.22)], 1, max_steps=80, step_clip=0.012)
        self.step("move_pose", xyz=P(-0.30, zc), target_pitch=0.15, target_yaw=yaw, gripper=1, step_clip=0.006, max_steps=160)   # lane start, low
        if not self.holding():
            raise Stop("lost_in_carry", "the mug slipped out of the gripper on the way to the microwave; re-perceive and continue")
        self.step("move_to", xyz=P(-0.15, zc + 0.005), gripper=1, target_yaw=yaw, step_clip=0.005, max_steps=120)                # slide to the door plane
        ladder = [(0.3, -0.15, zc + 0.035), (0.5, -0.07, zc + 0.035), (0.8, 0.01, zc + 0.03), (1.3, 0.07, zc + 0.025)]
        reached = None
        for pk, d_in, z in ladder:
            self.step("move_pose", xyz=P(d_in, z), target_pitch=pk, target_yaw=yaw, gripper=1, step_clip=0.004, max_steps=160)
            if not self.holding():
                raise Stop("lost_in_descent", "the mug left the gripper while entering the microwave; re-perceive and continue")
            reached = pk
        e = self.eef(); d_now = float((np.asarray(e[:2]) + np.asarray(off) - face) @ din)
        st.update(insert_depth_cm=round(d_now * 100, 1), insert_pitch_reached=reached, insert_yaw=round(yaw, 3))
        self.step("release", max_steps=15)
        low = self.eef()
        # free the rim: pivot to 1.55 one cm deeper and lower, then neutralise at the face while keeping the lane
        self.step("move_pose", xyz=P(min(d_now, 0.07) + 0.01, zc + 0.022), target_pitch=1.55, target_yaw=yaw, gripper=-1, step_clip=0.003, max_steps=120)
        for pk in (1.2, 0.8, 0.4):
            self.step("move_pose", xyz=P(min(d_now, 0.07) - 0.05, zc + 0.022), target_pitch=pk, target_yaw=yaw, gripper=-1, step_clip=0.002, max_steps=80)
        self.step("move_to", xyz=P(-0.15, tab + 0.26), gripper=-1, step_clip=0.008, max_steps=100)     # up and out along the lane
        rt.done.append(gi); rt.placed.append({"goal": gi, "xyz": [low[0] + off[0], low[1] + off[1], low[2]], "recv": "microwave", "floor_z": low[2], "kind": goal["kind"]})
        if not final:
            st["result"] = "placed_subgoal"
            return
        raise Stop("placed_not_terminated", "the mug was released inside the microwave but the task did not terminate; state and images are from that point - re-perceive and continue")

    def microwave_close(self, goal, gi):
        """swing the open door shut: closed-gripper contact on the door's exterior face near its free edge, then an arc about the
        hinge down to the opening face [task-family card 10_task_t9: exterior closure at low z, normal contact then the arc]."""
        rt, fr = self.rt, self._fr(); st = self.begin("microwave_close", goal); tab = fr["table"]
        cached = self._microwave; now = self._microwave_geometry(fr); mw = now or cached   # re-derive (the door may have moved); else the cached one
        if cached is not None and now is not None and abs(now["door_len"] - cached["door_len"]) > 0.2 * cached["door_len"]:
            mw = cached; st["door_geom"] = f"cached (re-measured door_len {now['door_len']:.3f} vs {cached['door_len']:.3f})"   # after the
        else:                                                               # insertion the door mask can swallow the arm / mug and read too long:
            st["door_geom"] = "re-measured" if now is not None else "cached"   # the untouched door then keeps its first geometry
        if mw is None:
            raise Stop("not_covered", "the microwave door could not be located: close it with the primitives")
        st["microwave"] = {k: v for k, v in mw.items() if k in ("face", "n", "t", "hinge", "edge", "door_dir", "door_out", "door_len")}
        if width(self.state()) < HOLD_HI:
            self.step("release")
        h = np.asarray(mw["hinge"][:2]); ed = np.asarray(mw["edge"][:2]); dout = np.asarray(mw["door_out"]); n = np.asarray(mw["n"]); t = np.asarray(mw["t"])
        L_ = float(np.linalg.norm(ed - h)); d0 = (ed - h) / (L_ or 1.0)
        # closed direction: along the opening face from the hinge toward the far side (|t| points away from the hinge)
        c_dir = t if (t @ (np.asarray(mw["face"][:2]) - h)) >= 0 else -t
        a0 = float(np.arctan2(d0[1], d0[0])); a1 = float(np.arctan2(c_dir[1], c_dir[0])); da = (a1 - a0 + np.pi) % (2 * np.pi) - np.pi
        st.update(door_len=round(L_, 3), sweep_deg=round(float(np.degrees(da)), 1))
        z = tab + 0.14                                                     # low exterior contact height [10_task_t9]
        r_push = max(0.06, L_ - 0.05)                                       # push point: 5 cm in from the free edge
        sgn = 1.0 if (np.asarray([-d0[1], d0[0]]) @ dout) >= 0 else -1.0  # which perpendicular is the exterior (rotates with the door)
        def pt(th, out):                                                   # push point after the door turned by th, `out` metres off its exterior face
            ang = a0 + th; dd = np.asarray([np.cos(ang), np.sin(ang)]); oo = sgn * np.asarray([-dd[1], dd[0]])
            return [float(h[0] + dd[0] * r_push + oo[0] * out), float(h[1] + dd[1] * r_push + oo[1] * out), z]
        e = self.eef(); self.move([e[0], e[1], max(e[2], tab + 0.26)], 1, max_steps=40)
        p0 = pt(0.0, 0.07)
        self.move([p0[0], p0[1], tab + 0.26], 1, max_steps=80, step_clip=0.012)
        self.step("move_to", xyz=p0, gripper=1, max_steps=60, step_clip=0.01)
        self.step("move_to", xyz=pt(0.0, 0.015), gripper=1, max_steps=40, step_clip=0.006)       # normal contact
        st["variant"].append("door_arc")
        ks = 8
        for k in range(1, ks + 1):
            self.step("move_to", xyz=pt(da * k / ks, 0.012), gripper=1, max_steps=50, step_clip=0.008)
        e = self.eef(); self.step("move_to", xyz=[e[0] - n[0] * 0.03, e[1] - n[1] * 0.03, tab + 0.26], gripper=1, max_steps=40)   # clear the view
        try:                                                                # diagnostic: is the opening now covered by the panel?  2 cm bins
            Q = self.rt.world_points(); Q = Q[(Q[:, 2] > tab + 0.04) & (Q[:, 2] < tab + 0.16)]   # along the face inside the opening span; a bin
            face2 = np.asarray(mw["face"][:2]); al = (Q[:, :2] - face2) @ t; dp = (Q[:, :2] - face2) @ (-n)   # counts as covered when points stand
            lane0 = float(mw.get("lane", 0.0)); cov = []                                              # 0.5-4 cm in FRONT of the face (the panel)
            for b in np.arange(lane0 - 0.08, lane0 + 0.08, 0.02):
                m_ = (al >= b) & (al < b + 0.02); cov.append(bool(((dp[m_] < -0.005) & (dp[m_] > -0.04)).sum() >= 30))
            st["door_cover"] = {"frac": round(sum(cov) / max(1, len(cov)), 2), "bins": "".join("1" if c else "0" for c in cov)}
        except Exception as ex:
            st["door_cover"] = str(ex)[:60]
        for pass_ in range(F.MICROWAVE_CLOSE["max_passes"]):               # perception-only closure check: re-fit the door line and
            dl = self._door_line(fr, h)                                    # sweep again from where the door actually is when it is still open
            if dl is None:
                st.setdefault("door_after", []).append(None); break
            ang = float(np.degrees(np.arctan2(np.cross(dl[2], c_dir), dl[2] @ c_dir)))
            st.setdefault("door_after", []).append(round(ang, 1))
            if abs(ang) <= F.MICROWAVE_CLOSE["closed_deg"]:
                break
            st["variant"].append(f"door_pass{pass_ + 2}")
            a_now = float(np.arctan2(dl[2][1], dl[2][0])); da2 = (a1 - a_now + np.pi) % (2 * np.pi) - np.pi
            def pt2(th, out):                                              # as pt(), from the re-measured door angle
                ang_ = a_now + th; dd = np.asarray([np.cos(ang_), np.sin(ang_)]); oo = sgn * np.asarray([-dd[1], dd[0]])
                return [float(h[0] + dd[0] * r_push + oo[0] * out), float(h[1] + dd[1] * r_push + oo[1] * out), z]
            q0 = pt2(0.0, 0.07); self.move([q0[0], q0[1], tab + 0.26], 1, max_steps=60, step_clip=0.012)
            self.step("move_to", xyz=q0, gripper=1, max_steps=60, step_clip=0.01)
            self.step("move_to", xyz=pt2(0.0, 0.015), gripper=1, max_steps=40, step_clip=0.006)
            for k in range(1, 5):
                self.step("move_to", xyz=pt2(da2 * k / 4, 0.010), gripper=1, max_steps=50, step_clip=0.008)
            over = np.sign(da2) * np.radians(F.MICROWAVE_CLOSE["over_deg"])
            self.step("move_to", xyz=pt2(da2 + over, 0.004), gripper=1, max_steps=40, step_clip=0.006)
            e = self.eef(); self.step("move_to", xyz=[e[0] - n[0] * 0.03, e[1] - n[1] * 0.03, tab + 0.26], gripper=1, max_steps=40)
        e = self.eef(); self.step("move_to", xyz=[e[0] - n[0] * 0.02, e[1] - n[1] * 0.02, tab + 0.26], gripper=1, max_steps=40)
        rt.done.append(gi)
        raise Stop("not_terminated", "the microwave door was swept toward the closed position but the task did not terminate: re-perceive and continue")

    def _env_source_clause(self, noun):
        """the SOURCE clause of the env's own task language for `noun` ("pick (up) the <adj> <noun> on|in the (top of
        the) (wooden) cabinet|stove|drawer"), or None.  The planner's plain `instruction` ("put the black bowl on the plate") drops that
        qualifier; a destination clause ("put the bowl IN the bottom drawer") must not match.
        -> (clause, fixture) or (None, None)."""
        try:
            env_lang = (self.tk.state.get(0).extras.get("task_language") or "").lower(); n_ = noun.lower()
            mm = re.search(r"\bpick(?:\s+up)?\s+the\s+(?:[\w-]+\s+){0,3}?" + re.escape(n_) +
                           r"\s+(on|in)\s+the\s+(top\s+of\s+the\s+)?(\w+\s+)?(drawer|stove|cabinet|rack|shelf)\b", env_lang)
            if mm is not None and (" and " not in env_lang[mm.start():mm.end()]) and not re.search(r"\b(put|place|push|move)\s+the\s+" + re.escape(n_), env_lang[:mm.start() + 1]):
                return env_lang[mm.start():mm.end()], mm.group(4)
        except Exception:
            pass
        return None, None

    def _bottle_shoulder_grasp(self, st, target, fr):
        """scripted top-down pinch of a standing wine bottle at its shoulder (family.BOTTLE_GRASP): the bottle is 15 cm tall,
        its body narrows to the shoulder at 8-10 cm and to the neck above 10 cm, with a cork on top.  Hover 30 cm up,
        re-centre from the wrist cloud, descend to the shoulder height; a descent that stalls > 3 cm high (a finger on the
        shoulder / the cork) is lifted, re-centred and retried.  -> 'H' or 'E' (then the VLA attempts run as before)."""
        bg = F.BOTTLE_GRASP; st["variant"].append("bottle_shoulder_grasp")
        if width(self.state()) < HOLD_HI:
            self.step("release")
        tab = fr["table"]; xy = [float(target[0]), float(target[1])]
        try:
            A = self.rt.world_points()
            Q = A[(np.hypot(A[:, 0] - xy[0], A[:, 1] - xy[1]) < bg["cyl_r"]) & (A[:, 2] > tab + bg["z_lo"]) & (A[:, 2] < tab + bg["z_hi"])]
            st["bottle_pts"] = int(len(Q))
            if len(Q) >= bg["min_pts"]:
                m = np.median(Q[:, :2], 0); xy = [float(m[0]), float(m[1])]; st["bottle_xy"] = _round4(xy)
            else:
                st["bottle_grasp"] = "no standing-bottle points"; return "E"     # lying bottle / wrong point: leave it to the VLA
        except Exception as ex:
            st["bottle_xy_error"] = str(ex)[:60]
        zc = tab + bg["z_close"]
        for j in range(bg["tries"]):
            e = self.eef(); self.step("move_to", xyz=[e[0], e[1], max(e[2], tab + bg["hover"])], gripper=-1, max_steps=40)
            self.step("move_to", xyz=[xy[0], xy[1], tab + bg["hover"]], gripper=-1, max_steps=80)
            try:                                               # wrist-cloud re-centring (the agentview median sits on the camera-side surface)
                ref = P.refine(self._map(cam="wrist"), self.eef(), self.eef()[2])
                if ref is not None and ref[2] <= P.REFINE_MAX_EXTENT and np.hypot(ref[0][0] - xy[0], ref[0][1] - xy[1]) <= 0.06:
                    st.setdefault("bottle_refine_cm", []).append(round(float(np.hypot(ref[0][0] - xy[0], ref[0][1] - xy[1])) * 100, 1))
                    xy = [float(ref[0][0]), float(ref[0][1])]
                    self.step("move_to", xyz=[xy[0], xy[1], tab + bg["hover"]], gripper=-1, max_steps=40)
            except Exception as ex:
                st["bottle_refine_error"] = str(ex)[:60]
            self.step("move_to", xyz=[xy[0], xy[1], zc], gripper=-1, max_steps=100, step_clip=0.006)
            ez = float(self.eef()[2]); st.setdefault("bottle_descent_z", []).append(round(ez - tab, 3))
            if ez > zc + bg["stall_tol"]:                      # blocked above the shoulder: a finger on the shoulder or the cork
                e = self.eef(); self.step("move_to", xyz=[e[0], e[1], e[2] + 0.05], gripper=-1, max_steps=30)
                continue
            self.step("set_gripper", gripper=1, steps=12)
            w = width(self.state()); st.setdefault("bottle_gap", []).append(round(w, 4))
            if bg["gap_min"] < w < bg["gap_max"]:
                e = self.eef(); self.step("move_to", xyz=[e[0], e[1], e[2] + 0.06], gripper=1, max_steps=30, step_clip=0.006)
                w2 = width(self.state()); st["bottle_gap_lifted"] = round(w2, 4)
                if bg["gap_min"] < w2 < bg["gap_max"]:
                    st["bottle_hang"] = round(ez - tab, 3)     # the bottle bottom was on the table when the fingers closed: it hangs this far
                    return "H"                                 # below the eef (neck grasp ~0.14): the carry must clear the receptacle by it
            self.step("release")
        return "E"

    def _pot_handle_grasp(self, st, target, fr, phrase=""):
        """scripted grasp of the side handle of a moka pot or frying pan [10_task_t8, 10_swap_t8]: locate the handle, turn the
        wrist so the fingers close across it, descend, close 12 steps, accept a gap in the handle range, lift.  -> 'H' or 'E'."""
        st["variant"].append("pot_handle_grasp")
        if width(self.state()) < HOLD_HI:
            self.step("release")
        # the handle: text segmentation first (its mask median = the loop's top-of-curve), point-cloud protrusion second
        phr_ = (str(phrase or "") + " " + str(((getattr(self, "target", None) or {}).get("phrase")) or "")).lower(); is_pan = "pan" in phr_; st["handle_phrase"] = phr_.strip()
        pg_ = F.PAN_GRASP if is_pan else {"z_lo": 0.04, "z_hi": 0.17, "d_lo": 0.035, "d_hi": 0.13, "z_floor": 0.035}   # search window of the handle: the frying pan's bar
        h = None if is_pan else self._pot_handle_xyz(target, fr); how = "point cloud"     # handle lies 2-3 cm over the table, 6-20 cm from the
        if h is not None and not (fr["table"] + 0.04 <= h[2] <= fr["table"] + 0.17):   # mask centroid (which sits near the pan's rim): text
            st["handle_rejected_pc"] = _round4(h); h = None                              # prompts with pan thresholds, no point-cloud protrusion
        prompts_ = ("the handle of the pan", "the pan handle", "the frying pan handle") if is_pan else ("the handle of the moka pot", "the moka pot handle", "the black handle of the moka pot")
        for hp in (() if h is not None else prompts_):
            r = self._seg(prompt=hp)
            if r is None:
                continue
            cand = list(r["world_xyz"]); dd = float(np.hypot(cand[0] - target[0], cand[1] - target[1]))
            if pg_["d_lo"] <= dd <= pg_["d_hi"] and fr["table"] + pg_["z_lo"] <= cand[2] <= fr["table"] + pg_["z_hi"] and cand[2] >= target[2] - 0.09:
                h, how = cand, f"seg:{hp}"; break
            st.setdefault("handle_rejected", []).append({"prompt": hp, "xyz": _round4(cand), "d_cm": round(dd * 100, 1), "pot_top": round(target[2], 3)})
        if h is None:
            st["handle"] = "not found"; return "E"
        st["handle"] = _round4(h); st["handle_from"] = how
        yaw = float(np.clip(np.arctan2(h[1] - target[1], h[0] - target[0]), -1.57, 1.57))   # fingers close across the radial tube [10_task_t8]
        st["handle_yaw"] = round(yaw, 3)
        u = np.asarray([h[0] - target[0], h[1] - target[1]]); u = u / (np.linalg.norm(u) or 1.0)
        z_close = float(np.clip(h[2] - 0.025, fr["table"] + pg_["z_floor"], fr["table"] + 0.13))      # the tube is just under the loop's top
        steps_ = ((0.0, 0.013), (0.0, -0.02), (0.02, 0.0)) if is_pan else ((0.0, 0.0), (0.0, -0.025), (0.015, -0.01))
        for j, (out, dz) in enumerate(steps_):   # up to three tries: at the handle height first, then lower, then further out along the handle
            hx, hy = h[0] + u[0] * out, h[1] + u[1] * out; z_close = max(z_close + dz, fr["table"] + min(0.03, pg_["z_floor"]))
            e = self.eef(); self.step("move_to", xyz=[e[0], e[1], max(e[2], fr["table"] + 0.22)], gripper=-1, max_steps=40)
            self.step("move_to", xyz=[hx, hy, fr["table"] + 0.20], gripper=-1, max_steps=80, target_yaw=yaw)
            self.step("move_to", xyz=[hx, hy, fr["table"] + 0.20], gripper=-1, max_steps=40, target_yaw=yaw)   # re-centre after the yaw drift
            self.step("move_to", xyz=[hx, hy, z_close], gripper=-1, max_steps=60, step_clip=0.008, target_yaw=yaw)
            self.step("set_gripper", gripper=1, steps=12)
            w = width(self.state()); st.setdefault("handle_gap", []).append(round(w, 4))
            if 0.013 < w < 0.035:
                e = self.eef(); self.step("move_to", xyz=[e[0], e[1], e[2] + 0.06], gripper=1, max_steps=30, step_clip=0.006, target_yaw=yaw)
                if 0.010 < width(self.state()) < 0.035:
                    return "H"
            self.step("release")
        return "E"

    def _pot_handle_xyz(self, target, fr):
        """the moka pot's side handle from the agentview point cloud: the cluster that protrudes beyond the body's edge radius
        near the top (the handle loop), its outer part -> [x, y, z_top] or None.  Geometry only, no task file."""
        try:
            P = self.rt.world_points()
        except Exception:
            return None
        zhi, zlo = target[2] + 0.03, target[2] - 0.10
        d = np.hypot(P[:, 0] - target[0], P[:, 1] - target[1])
        near = P[(d < 0.17) & (P[:, 2] > zlo) & (P[:, 2] < zhi)]
        if len(near) < 100:
            return None
        dn = np.hypot(near[:, 0] - target[0], near[:, 1] - target[1])
        body = near[dn < 0.04]
        c = body[:, :2].mean(0) if len(body) >= 30 else np.asarray(target[:2])
        rad = np.hypot(near[:, 0] - c[0], near[:, 1] - c[1])
        inner = rad[rad < 0.075]
        if len(inner) < 50:
            return None
        body_r = float(np.percentile(inner, 90))
        m = (rad > body_r + 0.012) & (rad < body_r + 0.10)
        cand, crad = near[m], rad[m]
        if len(cand) < 12:
            return None
        ang = np.arctan2(cand[:, 1] - c[1], cand[:, 0] - c[0])
        bins = np.linspace(-np.pi, np.pi, 17); hist, _ = np.histogram(ang, bins)
        k = int(np.argmax(hist))
        if hist[k] < 12:
            return None
        lo, hi = bins[max(0, k - 1)], bins[min(16, k + 2)]
        sel = (ang >= lo) & (ang < hi)
        S, Sr = cand[sel], crad[sel]
        outer = S[Sr >= np.percentile(Sr, 60)]                 # the outer part of the loop, clear of the body
        return [float(outer[:, 0].mean()), float(outer[:, 1].mean()), float(np.percentile(S[:, 2], 85))]

    def _carry_z(self, rcls, cls):
        """carry height (eef z) for this scene type, receptacle class and object class (family.CARRY)."""
        frame = self._frame(); tab = F.CARRY[frame]
        if frame == "OBJECT" and cls == "tall":
            return F.TALL_OBJECT_CARRY
        return tab.get(rcls, tab["other"])

    # ---- push the plate to the front of the stove [goal_swap_t5] ---------------------------------------------------------------
    def _front_of_stove(self):
        """target xy for a plate pushed 'to the front of the stove': the stove's footprint edge that faces the agentview camera,
        plus the plate radius and a gap (family.PUSH_FRONT) -> [x, y] or None when the stove is not found by name."""
        try:
            r = self._seg(prompt="stove")
            ext = P.footprint_extent(self._map(), r.get("box")) if r is not None and r.get("box") else None
            if ext is None:
                return None
            lo, hi = ext; c = (lo + hi) / 2.0; d = self._cam_xy() - c
            self._front_dbg = {"stove_lo": _round4(lo.tolist()), "stove_hi": _round4(hi.tolist()), "score": r.get("score")}
            u = np.array([np.sign(d[0]), 0.0]) if abs(d[0]) >= abs(d[1]) else np.array([0.0, np.sign(d[1])])
            half = float(np.abs((hi - lo) / 2.0) @ np.abs(u))
            t = c + u * (half + F.PUSH_FRONT["plate_r"] + F.PUSH_FRONT["gap"])
            return [float(t[0]), float(t[1])]
        except Exception:
            return None

    def push_front(self, goal, gi, st, recv, off=None):
        """the push chunk: carry the rim-held plate, gripper closed, to the zone in front of the stove and release it there."""
        rt = self.rt; fr = self._fr()
        st["variant"].append("push_front")
        stove = recv["_xyz"]
        ft = getattr(self, "_front_early", None)               # "the front of the stove" from the stove's own footprint (camera-facing
        if ft is not None:                                     # edge + plate radius + gap)
            tgt = [ft[0], ft[1], F.PUSH_FRONT["z"]]; st["front_target"] = _round4(tgt); st["front_from"] = "stove footprint, camera side"; knob = None; k = None
            if PUSH_HELD and off is not None and float(np.hypot(off[0], off[1])) <= F.PUSH_FRONT["plate_r"]:   # the rim-held plate hangs beside the gripper: aim its centre, not the hand
                tgt = [ft[0] - off[0], ft[1] - off[1], tgt[2]]; st["front_aim"] = "plate centre"
            if recv.get("how") == "pixels":
                st["planner_target"] = _round4(stove[:2]); st["planner_vs_derived_cm"] = round(float(np.hypot(stove[0] - ft[0], stove[1] - ft[1])) * 100, 1)
        elif recv.get("how") == "pixels":                      # the planner pointed at the target zone: go there
            tgt = [stove[0], stove[1], F.PUSH_FRONT["z"]]; st["front_target"] = _round4(tgt); st["front_from"] = "planner pixels"; knob = None; k = None
            if PUSH_HELD and off is not None and float(np.hypot(off[0], off[1])) <= F.PUSH_FRONT["plate_r"]:
                tgt = [tgt[0] - off[0], tgt[1] - off[1], tgt[2]]; st["front_aim"] = "plate centre"
        else:
            knob = self._knob()
        k = list(knob["world_xyz"]) if knob is not None else None
        if k is not None and (np.hypot(k[0] - stove[0], k[1] - stove[1]) > 0.25 or abs(k[2] - stove[2]) > 0.12):
            st["knob_rejected"] = _round4(k); k = None               # a 'knob' far from the stove is something else
        if k is not None:
            d = np.asarray(k[:2]) - np.asarray(stove[:2]); nn = float(np.linalg.norm(d)) or 1.0; u = d / nn
            tgt = [k[0] + F.PUSH_FRONT["beyond_knob"] * u[0], k[1] + F.PUSH_FRONT["beyond_knob"] * u[1], F.PUSH_FRONT["z"]]
            st["knob"] = _round4(k)
        elif recv.get("how") != "pixels" and ft is None:        # no planner point and no knob: the chunk cannot guess the zone
            raise Stop("need_receptacle_pixels", "the plate is held but the target zone is unknown: call approach again with receptacle_pixels on the spot where the plate must end up")
        st["front_target"] = _round4(tgt)
        e = self.eef(); self.step("move_to", xyz=[e[0], e[1], max(e[2], F.PUSH_FRONT["z"] + 0.06)], gripper=1, max_steps=40, step_clip=F.PUSH_FRONT["step_clip"])
        self.move([tgt[0], tgt[1], self.eef()[2]], 1, max_steps=100, step_clip=F.PUSH_FRONT["step_clip"])
        if not self.holding():
            raise Stop("lost_in_carry", "the plate slipped out of the gripper during the carry; state and images are from that point - re-perceive and continue")
        self.step("move_to", xyz=tgt, gripper=1, max_steps=60, step_clip=F.PUSH_FRONT["step_clip"])
        if not self.holding():
            raise Stop("lost_in_carry", "the plate slipped out of the gripper during the descent; state and images are from that point - re-perceive and continue")
        for _k in range(6):                                    # lower until the plate rests, then open
            e = self.eef(); self.step("move_to", xyz=[tgt[0], tgt[1], max(e[2] - 0.03, fr["floor"] or 0)], gripper=1, max_steps=8, step_clip=F.DESCENT_CLIP[self._frame()])
            if e[2] - self.eef()[2] < 0.01:
                break
        self.step("release", max_steps=20)
        e = self.eef(); self.step("move_to", xyz=[e[0], e[1], e[2] + 0.08], gripper=-1, max_steps=30)
        rt.done.append(gi)
        raise Stop("placed_not_terminated", "the plate was carried to the knob side of the stove and released but the task did not terminate: re-perceive and continue")

    # ---- fixtures ----------------------------------------------------------------------------------------------------------------
    def turn_stove(self, goal, gi):
        """the stove chunk: locate the knob (by name, from the cache, or from the planner's pixels), hover over it and run the VLA
        contact skills for 'turn on / off the stove', re-centred on the knob before every pass."""
        rt = self.rt; st = self.begin("turn_stove", goal)
        verb = "turn off the stove" if "turn off" in rt.lang().lower() else "turn on the stove"
        at_home = self.home is not None and np.linalg.norm(np.asarray(self.eef()) - np.asarray(self.home)) < 0.03 and not rt.done
        if at_home:                                            # from the untouched home pose the VLA contact skill runs directly [goal_swap_t7, goal_task_t7]
            st["variant"].append("home_contact_pick")
            hp = F.STOVE["home_pick"]
            self.step("pi0_pick", prompt=verb, max_chunks=hp["max_chunks"], lift_thresh=hp["lift"], gripper_closed_thresh=hp["closed"])
        knob = self._knob()
        if knob is None and getattr(self, "_knob_cache", None) is not None:   # with a pot on the stove the knob prompt can return the pot's lid
            knob = self._knob_cache; st["variant"].append("knob_cached")      # knob (filtered out): the stove knob is a fixture, use the position seen earlier [10_swap_t2]
        if knob is None and getattr(self, "_fixture_hint", None):            # the planner pointed at the knob (pixels with prompt 'stove')
            pts = self._bp(self._fixture_hint)
            if pts:
                knob = {"world_xyz": np.median(np.asarray(pts, dtype=float), 0).tolist()}; st["variant"].append("knob_from_pixels")
        if knob is None:                                                      # not by name, not cached, no pixels: hand back
            if at_home:
                raise Stop("not_covered", f"'{verb}' did not terminate from the home pose and the knob was not found by name: continue with the primitives")
            raise Stop("not_covered", "the stove knob was not found by name: continue with the primitives")
        k = list(knob["world_xyz"]); st["knob"] = _round4(k)
        if width(self.state()) < HOLD_HI:
            self.step("release")
        e = self.eef(); self.move([e[0], e[1], max(e[2], F.STOVE["knob_hover_z"] + 0.05)], -1, max_steps=40)
        self.move([k[0], k[1], F.STOVE["knob_hover_z"]], -1, max_steps=80)
        st["variant"].append("knob_doubled")
        self.step("pi0_doubled", prompt=verb, max_chunks=F.STOVE["doubled"]["max_chunks"])
        hp = F.STOVE["home_pick"]
        for k_ in range(2):                                     # two more passes; every pass starts RE-CENTRED on the knob-local pose,
            e = self.eef()                                      # so a later pass finishes what the first began
            if np.hypot(e[0] - k[0], e[1] - k[1]) > 0.03 or e[2] < F.STOVE["knob_hover_z"] - 0.02:
                self.move([e[0], e[1], max(e[2], F.STOVE["knob_hover_z"] + 0.05)], -1, max_steps=40)
                self.move([k[0], k[1], F.STOVE["knob_hover_z"]], -1, max_steps=80)
            st["variant"].append(f"knob_pass{k_ + 2}")
            if k_ == 0 and not at_home:
                self.step("pi0_pick", prompt=verb, max_chunks=hp["max_chunks"], lift_thresh=hp["lift"], gripper_closed_thresh=hp["closed"])
            else:
                self.step("pi0_doubled", prompt=verb, max_chunks=F.STOVE["doubled"]["max_chunks"])
        rt.done.append(gi)
        st["result"] = "contact_done_unverified"
        if len([g for g in L.all_goals(rt.lang()) if g["chunk"]]) == 1:
            raise Stop("not_terminated", f"'{verb}' contact skills ran but the task did not terminate: re-perceive and continue")

    def open_drawer(self, goal, gi):
        """the open-drawer chunk: locate the named drawer's handle, try the opening routes in order (scripted pinch-and-pull, VLA
        contact skill from the current pose, pitched low pre-pose + VLA pull) and accept the result only when the named drawer
        shows its floor cavity or its handle bar was held through the whole pull."""
        rt = self.rt; st = self.begin("open_drawer", goal)
        which = L.drawer_which(goal["subject"]); st["which"] = which
        if width(self.state()) < HOLD_HI:
            self.step("release")
        before = self._seg(prompt=f"the {which} drawer handle") or self._seg(prompt=F.DRAWER_OPEN["handle_prompt"].format(which=which)) or self._seg(prompt=F.DRAWER_OPEN["handles_prompt"])
        hb = list(before["world_xyz"]) if before else None
        if hb is not None and which in F.DRAWER_OPEN["handle_above_table"]:
            ez = self._fr()["table"] + F.DRAWER_OPEN["handle_above_table"][which]   # the handles share one vertical line, so keep xy and use the named
            if abs(hb[2] - ez) > 0.03:                                               # drawer's handle height
                st["handle_z_fixed"] = {"seen": round(hb[2], 3), "used": round(ez, 3)}; hb = [hb[0], hb[1], ez]
        st["handle_before"] = _round4(hb) if hb else None
        def moved_since():                                     # horizontal distance the handle moved since the start (None = not seen)
            a = self._seg(prompt=f"the {which} drawer handle") or self._seg(prompt=F.DRAWER_OPEN["handle_prompt"].format(which=which))
            if hb is None or a is None:
                return None
            ha = list(a["world_xyz"]); return float(np.hypot(ha[0] - hb[0], ha[1] - hb[1]))

        if RELOCATE and hb is not None:
            try:
                self._relocate_blocker(rt, gi, hb, st)
            except Stop:
                raise
            except Exception as ex:
                st["relocate_error"] = str(ex)[:100]
        routes = ["doubled", "low"] if which in ("top", "middle") else ["low", "doubled"]
        if F.DRAWER_OPEN.get("scripted_first") and which in F.DRAWER_OPEN["scripted_drawers"] and hb is not None:
            pt_ = F.DRAWER_OPEN.get("pinch_top") or {}         # scripted pinch on the handle bar first; bottom handle: vertical pinch only when enabled (family.py), otherwise
            first = "pinch_top" if (which == "bottom" and pt_.get("enabled")) else None if which == "bottom" else "pinch"   # the bottom bar keeps the VLA routes
            routes = ([first] if first else []) + routes
        routes = routes * int(F.DRAWER_OPEN.get("rounds", 1))  # repeat the routes, returning to the home pose before each retry
        def cavity_ok():                                       # does the NAMED drawer show its floor at the expected height?
            try:                                               # a route can open the wrong drawer while the handle mask follows it: verify
                r_ = self._seg(prompt=f"the open {which} drawer", min_score=0.08) or self._seg(prompt="the open drawer", min_score=0.08)   # the open
                cav = self._cavity(r_, self._fr()["table"]) if r_ is not None else None                                                   # drawer by
                exp = self._fr()["table"] + F.DRAWER_OPEN["floor_above_table"][which]                                                     # its floor
                ok_ = cav is not None and abs(cav[2] - exp) < F.DRAWER_OPEN["floor_tol"] and max(cav[4], cav[5]) < F.DRAWER_OPEN["cavity_extent_max"]   # height
                st.setdefault("open_checks", []).append({"cavity": None if cav is None else _round4(list(cav[:3])), "extent": None if cav is None else _round4([cav[4], cav[5]]), "expected_z": round(exp, 3), "ok": bool(ok_)})
                return bool(ok_)
            except Exception as ex:
                st.setdefault("open_checks", []).append(str(ex)[:60]); return False
        moved = None
        for ri, route in enumerate(routes):
            if ri > 0 and self.home is not None:               # retry from the home pose (the skill was recorded from there)
                try:
                    e = self.eef(); self.move([e[0], e[1], max(e[2], self._fr()["table"] + 0.25)], -1, max_steps=40)
                    self.step("move_pose", xyz=[self.home[0], self.home[1], max(self.home[2], self._fr()["table"] + 0.22)], target_pitch=0.0, target_yaw=0.0, gripper=-1, step_clip=0.02, max_steps=150)
                except Exception:
                    pass
            if route == "pinch":                               # scripted: fingers horizontal, straddle the bar vertically, close, pull out
                st["variant"].append("pinch_pull"); sp = F.DRAWER_OPEN["pinch"]
                u = self._pull_axis(hb, which); st["pull_axis"] = _round4(u.tolist()); st["pull_dbg"] = getattr(self, "_pull_dbg", None)
                if abs(u[1]) < 0.7:                            # move_pose's pitch tilts the tool only in the world y-z plane: a face along x
                    st["pinch_skip"] = "pull axis not along y"; continue   # cannot be reached this way -> VLA routes
                yaw = float(np.arctan2(u[1], u[0]) - np.pi / 2 + sp["yaw_off"])   # yaw 0 for a +y pull: the fingers then straddle the bar vertically
                yaw = float(yaw - np.pi if yaw > np.pi / 2 else yaw + np.pi if yaw < -np.pi / 2 else yaw)   # the fingers are symmetric: fold the yaw
                                                                                      # into [-pi/2, pi/2], which the controller reaches reliably
                pk_ = sp["pitch_bottom"] if which == "bottom" else sp["pitch"]    # bottom handle (5 cm over the table): a steeper tilt keeps the hand off the table
                pitch = float(pk_ if u[1] > 0 else -pk_)                            # tilt the fingertips toward -u (into the face)
                hb0 = list(hb); pre_out = sp["pre_out"]
                try:
                    tab_ = self._fr()["table"]
                    Q0 = np.asarray(self.tk.state.load("agentview_world_high.npz", step=0), dtype=float).reshape(-1, 3); Q0 = Q0[np.isfinite(Q0).all(1)]
                    Q0 = Q0[(Q0[:, 2] > tab_ + 0.03) & (Q0[:, 2] < tab_ + 0.30)]; v_ = np.asarray([-u[1], u[0]])
                    rel0 = Q0[:, :2] - np.asarray(hb[:2]); al0 = rel0 @ u; la0 = rel0 @ v_
                    sel0 = (al0 > 0.03) & (al0 < 0.20) & (np.abs(la0) < 0.12)
                    if int(sel0.sum()) > F.DRAWER_OPEN.get("corridor_min_pts", 200):   # obstacle in the corridor: pinch the bar 3 cm away from it along
                        side_ = float(np.sign(np.median(la0[sel0])) or 1.0)           # the bar and start closer in (the housing is ~7 cm wide)
                        hb = [hb[0] - v_[0] * side_ * sp.get("side_shift", 0.03), hb[1] - v_[1] * side_ * sp.get("side_shift", 0.03), hb[2]]
                        pre_out = sp.get("pre_out_blocked", 0.08)
                        st["corridor"] = {"pts": int(sel0.sum()), "lat_median": round(float(np.median(la0[sel0])), 3), "hb_shift": _round4([hb[0] - hb0[0], hb[1] - hb0[1]]), "pre_out": pre_out}
                except Exception as ex:
                    st["corridor"] = str(ex)[:60]
                pre = [hb[0] + u[0] * pre_out, hb[1] + u[1] * pre_out, hb[2] + sp["dz"]]
                e = self.eef(); self.move([pre[0], pre[1], max(e[2], hb[2] + 0.15)], -1, max_steps=60)
                self.step("move_pose", xyz=pre, target_pitch=pitch, target_yaw=yaw, gripper=-1, step_clip=0.006, max_steps=200)
                try:                                           # debug: tool axis / closing axis in the world after the tilt
                    from scipy.spatial.transform import Rotation as _R
                    q = self.state()["robot0_eef_quat"]; Rm = _R.from_quat([q[0], q[1], q[2], q[3]]).as_matrix()
                    st["pinch_dbg"] = {"tool_axis": _round4(Rm[:, 2].tolist()), "close_axis": _round4(Rm[:, 1].tolist()), "eef": _round4(list(self.eef())), "pre": _round4(pre), "yaw": round(yaw, 3), "u": _round4(u.tolist())}
                except Exception as ex:
                    st["pinch_dbg"] = str(ex)[:60]
                at = [hb[0] - u[0] * sp["in_past"], hb[1] - u[1] * sp["in_past"], hb[2] + sp["dz"]]   # bar between the open fingers
                self.step("move_to", xyz=at, gripper=-1, max_steps=80, step_clip=0.006)
                self.step("set_gripper", gripper=1, steps=10)
                w_ = width(self.state()); st["pinch_width"] = round(w_, 4)
                if w_ > sp["bar_max"] or w_ < 0.004:           # nothing / something wrong between the fingers
                    self.step("release"); e = self.eef(); self.step("move_to", xyz=[e[0] + u[0] * 0.10, e[1] + u[1] * 0.10, e[2] + 0.05], gripper=-1, max_steps=40)
                else:
                    for k in range(1, 7):
                        q_ = [hb[0] + u[0] * sp["pull"] * k / 6, hb[1] + u[1] * sp["pull"] * k / 6, hb[2] + sp["dz"]]
                        self.step("move_to", xyz=q_, gripper=1, max_steps=60, step_clip=0.005)
                        if width(self.state()) < 0.004:        # the bar slipped out
                            st["pinch_slip_at"] = k; break
                    else:
                        st["pinch_pulled"] = True              # bar held through all 6 pull steps
                    self.step("release"); e = self.eef(); self.step("move_to", xyz=[e[0] + u[0] * 0.06, e[1] + u[1] * 0.06, e[2] + 0.08], gripper=-1, max_steps=40)
            elif route == "pinch_top":
                st["variant"].append("pinch_top"); sp = F.DRAWER_OPEN["pinch_top"]
                u = self._pull_axis(hb, which); st["pull_axis"] = _round4(u.tolist()); st["pull_dbg"] = getattr(self, "_pull_dbg", None)   # closing axis along
                yaw = 0.0 if abs(u[1]) >= abs(u[0]) else float(np.pi / 2)             # the pull axis (pitch 0 / yaw 0 closes along y); hand centre 2 cm
                at = [hb[0] + u[0] * sp["fwd"], hb[1] + u[1] * sp["fwd"], hb[2] + sp["dz"]]   # out from the bar: the back finger drops into the 2.6 cm
                e = self.eef(); self.move([at[0], at[1], max(e[2], hb[2] + sp["above"])], -1, max_steps=60)   # bar-face gap, the front finger in free air
                self.step("move_pose", xyz=[at[0], at[1], hb[2] + sp["above"]], target_pitch=0.0, target_yaw=yaw, gripper=-1, step_clip=0.006, max_steps=150)
                self.step("move_to", xyz=at, gripper=-1, max_steps=80, step_clip=0.005)
                e = self.eef(); st["pinch_top_dbg"] = {"at": _round4(at), "eef": _round4(list(e)), "yaw": round(yaw, 3), "u": _round4(u.tolist())}
                if e[2] > at[2] + sp["reach_tol"]:              # blocked above the bar (cabinet top / handle post): leave it to the VLA routes
                    st["pinch_top_blocked"] = round(e[2] - at[2], 3); self.step("move_to", xyz=[e[0], e[1], e[2] + 0.10], gripper=-1, max_steps=40)
                else:
                    self.step("set_gripper", gripper=1, steps=10)
                    w_ = width(self.state()); st["pinch_width"] = round(w_, 4)
                    if w_ > sp["bar_max"] or w_ < 0.004:       # nothing / something wrong between the fingers
                        self.step("release"); e = self.eef(); self.step("move_to", xyz=[e[0], e[1], e[2] + 0.10], gripper=-1, max_steps=40)
                    else:
                        for k in range(1, 7):
                            q_ = [at[0] + u[0] * sp["pull"] * k / 6, at[1] + u[1] * sp["pull"] * k / 6, at[2]]
                            self.step("move_to", xyz=q_, gripper=1, max_steps=60, step_clip=0.005)
                            if width(self.state()) < 0.004:    # the bar slipped out
                                st["pinch_slip_at"] = k; break
                        else:
                            st["pinch_pulled"] = True
                        self.step("release"); e = self.eef(); self.step("move_to", xyz=[e[0], e[1], e[2] + 0.10], gripper=-1, max_steps=40)
            elif route == "doubled":                           # contact skill from the current pose [goal_task_t3]
                st["variant"].append("doubled")
                d = F.DRAWER_OPEN["top"]["doubled"]
                self.step("pi0_doubled", prompt=f"open the {which} drawer of the cabinet", max_chunks=d["max_chunks"])
            else:                                              # pitched low pre-pose at the handle + spatial pull [goal_task_t0]
                if hb is None:
                    continue
                st["variant"].append("low_pitched_pull"); po = F.DRAWER_OPEN["low"]["pose"]
                zp = hb[2] + 0.02 if which != "bottom" else po["z"]        # bottom drawer: the card's pre-pose height; other drawers: 2 cm above their own handle
                e = self.eef()
                self.move([hb[0], hb[1], max(e[2], zp + 0.12)], -1, max_steps=60)
                self.step("move_pose", xyz=[hb[0], hb[1], zp], target_pitch=po["pitch"], target_yaw=po["yaw"], gripper=-1,
                          step_clip=po["step_clip"], max_steps=po["max_steps"])
                d = F.DRAWER_OPEN["low"]["doubled"]
                self.step("pi0_doubled", prompt=d["prompt"].format(which=which), max_chunks=d["max_chunks"])
            moved = moved_since()
            st["handle_moved_" + route] = None if moved is None else round(moved, 3)
            pulled_ok = bool(st.pop("pinch_pulled", False)) and moved is not None and moved >= F.DRAWER_OPEN.get("pulled_open_min", 0.10)
            cav_ok = cavity_ok()                               # the named drawer shows its floor: open
            if not cav_ok and pulled_ok:                       # the bar was held through the whole pull and the handle moved far enough: open
                st["open_by_pull"] = round(moved, 3)
            if cav_ok or pulled_ok:                            # the drawer IS open; a further VLA route would only disturb the scene
                moved = 0.10; break
            moved = 0.0                                        # handle moved / unknown but no floor of THIS drawer: not open, try the next route
        if moved is None:                                      # the handle was not re-found: do not assume the
            try:                                               # drawer is open.  Second cue: an open
                r_ = self._seg(prompt=f"the open {which} drawer", min_score=0.08) or self._seg(prompt="the open drawer", min_score=0.08)   # drawer shows a
                cav = self._cavity(r_, self._fr()["table"]) if r_ is not None else None                                                   # floor cavity
                ok_ = cav is not None and (which == "bottom" or cav[2] > self._fr()["table"] + 0.10) and max(cav[4], cav[5]) < 0.28
                st["open_check"] = {"cavity": None if cav is None else _round4(list(cav[:3])), "extent": None if cav is None else _round4([cav[4], cav[5]]), "ok": bool(ok_)}
                moved = 0.10 if ok_ else 0.0
            except Exception as ex:
                st["open_check"] = str(ex)[:60]
        if moved is not None and moved < 0.06:
            raise Stop("open_unverified", f"the {which} drawer handle did not move after the contact skill: look at the images; if the drawer is closed, open it with the primitives, then call approach for the next object")
        rt.done.append(gi)
        # restore a neutral pose for what follows
        e = self.eef(); self.step("move_pose", xyz=[e[0], e[1], max(e[2], self._fr()["table"] + 0.22)], target_pitch=0.0, target_yaw=0.0, gripper=-1, step_clip=0.02, max_steps=150)

    def _pull_axis(self, hb, which):
        """horizontal pull direction of a drawer: perpendicular to the handle bar (PCA of the handle mask), pointing away from the
        cabinet body.  The SAM3 cabinet centroid is biased to the camera side so it only sets the sign."""
        try:
            r = self._seg(prompt=f"the {which} drawer handle") or self._seg(prompt=F.DRAWER_OPEN["handle_prompt"].format(which=which))
            W = self._map(); H, Wd = W.shape[:2]; x1, y1, x2, y2 = [int(round(float(v))) for v in r["box"]]
            x1, y1, x2, y2 = max(0, x1), max(0, y1), min(Wd - 1, x2), min(H - 1, y2)
            D = W[y1:y2 + 1, x1:x2 + 1].reshape(-1, 3); D = D[np.isfinite(D).all(1)]
            D = D[(np.hypot(D[:, 0] - hb[0], D[:, 1] - hb[1]) < 0.08) & (np.abs(D[:, 2] - hb[2]) < 0.03)]
            c = D[:, :2].mean(0); U, S, Vt = np.linalg.svd(D[:, :2] - c, full_matrices=False); tb = Vt[0]
            u = np.asarray([-tb[1], tb[0]])
        except Exception:
            u = np.asarray([0.0, 1.0])
        u = np.asarray([1.0, 0.0]) if abs(u[0]) >= abs(u[1]) else np.asarray([0.0, 1.0])
        try:                                                    # sign: the drawer pulls toward the EMPTY side; the body side is full of points.
            tab_ = self._fr()["table"]                          # Count only points well above the table (12-30 cm): the cabinet's upper body
            try:
                Q = np.asarray(self.tk.state.load("agentview_world_high.npz", step=0), dtype=float).reshape(-1, 3)   # first frame's map, before the arm occludes the cabinet
                Q = Q[np.isfinite(Q).all(1)]; src_ = "step0"
            except Exception:
                Q = self.rt.world_points(); src_ = "latest"
            Q = Q[(Q[:, 2] > tab_ + 0.12) & (Q[:, 2] < tab_ + 0.30)]
            rel = Q[:, :2] - np.asarray(hb[:2]); al = rel @ u; la = rel @ np.asarray([-u[1], u[0]])
            n_pos = int(((al > 0.05) & (al < 0.25) & (np.abs(la) < 0.10)).sum()); n_neg = int(((al < -0.05) & (al > -0.25) & (np.abs(la) < 0.10)).sum())
            if n_pos > n_neg:
                u = -u
            self._pull_dbg = {"n_pos": n_pos, "n_neg": n_neg, "map": src_}
        except Exception:
            body = self._seg(prompt="the cabinet") or self._seg(prompt="the wooden cabinet")
            if body is not None and float((np.asarray(hb[:2]) - np.asarray(body["world_xyz"][:2])) @ u) < 0:
                u = -u
        return u / (float(np.linalg.norm(u)) or 1.0)

    def _relocate_blocker(self, rt, gi, hb, st):
        """before opening a drawer: if a LATER placement goal's object stands in the drawer's travel path (in front of the handle,
        within the drawer's width), pick it with the plain VLA grasp and set it down beside the path, then let the opening go on.
        Geometry only: pull axis = cabinet body -> handle; path = along [-3, +24] cm, lateral within 18 cm; shift 22 cm sideways."""
        goals = L.all_goals(rt.lang()); R = F.RELOCATE
        later = [g for g in goals[gi + 1:] if g["kind"] == "place" and L.recv_class(g.get("object") or "") == "drawer"]
        if not later:
            return
        body = self._seg(prompt="the cabinet") or self._seg(prompt="the wooden cabinet")
        if body is None:
            st["relocate"] = "cabinet not found"; return
        u = np.asarray(hb[:2]) - np.asarray(body["world_xyz"][:2]); nn = float(np.linalg.norm(u))
        if nn < 0.05:
            st["relocate"] = "pull axis unclear"; return
        u = u / nn; v = np.asarray([-u[1], u[0]]); fr = self._fr()
        for g in later:
            phrase = L.short_phrase(g["subject"]); r = self._seg(prompt=phrase)
            if r is None:
                continue
            p = np.asarray(r["world_xyz"][:2]); along = float((p - np.asarray(hb[:2])) @ u); lat = float((p - np.asarray(hb[:2])) @ v)
            info = {"object": phrase, "xy": _round4(p.tolist()), "along": round(along, 3), "lat": round(lat, 3)}
            if not (R["along"][0] < along < R["along"][1] and abs(lat) < R["lat"]):
                info["in_path"] = False; st["relocate"] = info; continue
            info["in_path"] = True; st["relocate"] = info
            W = self._map(); cands = []                         # free set-down spots around the object, outside the drawer's path;
            for rad_ in (R["shift"], R["shift"] + 0.08):
              for ang in np.radians(np.arange(0, 360, 30)):     # the one nearest the table centre wins (searched BEFORE the pick)
                q = p + rad_ * np.asarray([np.cos(ang), np.sin(ang)])
                al2 = float((q - np.asarray(hb[:2])) @ u); la2 = float((q - np.asarray(hb[:2])) @ v)
                if R["along"][0] < al2 < R["along"][1] and abs(la2) < R["lat"] + 0.04:
                    continue                                    # still in the drawer's path
                if off_workspace([float(q[0]), float(q[1]), fr["table"]], fr):
                    continue
                occ = P.occupancy(W, q, r=0.09)
                if occ is None or occ > 300:
                    continue
                cands.append((float(np.hypot(q[0], q[1])), occ, q))
            if not cands:
                info["result"] = "no free spot: not touched"; return
            cands.sort(key=lambda c: (c[0], c[1])); dest = cands[0][2]
            info["dest"] = _round4(dest.tolist()); info["n_cands"] = len(cands)
            cls = L.obj_class(phrase); pk = F.PICK.get(cls, F.PICK["other"])
            hover = [float(p[0]), float(p[1]), max(fr["table"] + R["hover_dz"], fr["table"] + F.PRE_MIN_ABOVE_TABLE)]
            e = self.eef(); self.move([e[0], e[1], max(e[2], hover[2])], -1, max_steps=40); self.move(hover, -1, max_steps=80)
            res, _ = self.step("pi0_pick", prompt=pk["prompt"].format(phrase=phrase), max_chunks=pk["max_chunks"], lift_thresh=pk["lift"], gripper_closed_thresh=0.06)
            sig, inf = self._signature(res, pk["lift"]); st["steps"][-1].update(sig=sig, **inf)
            if sig != "H":
                info["result"] = f"pick {sig}: left in place"; return
            self.step("set_gripper", gripper=1, steps=pk["firm"])
            e = self.eef(); cz = fr["table"] + 0.22
            self.step("move_to", xyz=[e[0], e[1], cz], gripper=1, max_steps=60, step_clip=F.LOADED_CLIP.get(cls, F.LOADED_CLIP["other"]))
            if not self.holding():
                info["result"] = "lost at lift: left in place"; return
            self.move([float(dest[0]), float(dest[1]), cz], 1, max_steps=100, step_clip=F.LOADED_CLIP.get(cls, F.LOADED_CLIP["other"]))
            for _k in range(8):                                 # lower until the object rests, then open
                e = self.eef(); self.step("move_to", xyz=[float(dest[0]), float(dest[1]), max(e[2] - 0.03, fr["table"] + 0.01)], gripper=1, max_steps=8, step_clip=F.DESCENT_CLIP[self._frame()])
                if e[2] - self.eef()[2] < 0.01:
                    break
            self.step("release", max_steps=20)
            e = self.eef(); self.step("move_to", xyz=[e[0], e[1], e[2] + 0.10], gripper=-1, max_steps=30)
            info["result"] = "moved aside"; st["variant"].append("relocated_blocker")
            try:                                                # the VLA's drawer skill expects the home start pose: return there
                if self.home is not None:
                    e = self.eef(); self.move([e[0], e[1], max(e[2], fr["table"] + 0.25)], -1, max_steps=40)
                    self.move([self.home[0], self.home[1], max(self.home[2], fr["table"] + 0.22)], -1, max_steps=100)
                    self.step("move_pose", xyz=[self.home[0], self.home[1], max(self.home[2], fr["table"] + 0.22)], target_pitch=0.0, target_yaw=0.0, gripper=-1, step_clip=0.02, max_steps=150)
                    info["returned_home"] = _round4(list(self.home[:3]))
            except Exception as ex:
                info["home_error"] = str(ex)[:60]
            return

    def close_drawer(self, goal, gi):
        """the close-drawer chunk: push the open drawer shut along its slide axis (from the visible drawer floor and the cabinet
        body), engaging its handle; the open length is re-measured after each push, and the VLA close skill is the fallback."""
        rt = self.rt; st = self.begin("close_drawer", goal); fr = self._fr()
        which = L.drawer_which(goal["subject"]); st["which"] = which
        if width(self.state()) < HOLD_HI:
            self.step("release")
        e = self.eef(); self.move([e[0], e[1], max(e[2], fr["table"] + 0.28)], -1, max_steps=40)
        # slide axis from the visible drawer floor: its long axis; the cabinet body is the end with tall structure beyond it
        fl = getattr(self, "_drawer_floor", None)
        if fl is None:
            try:
                _, _ = self._drawer_target(goal, fr); fl = getattr(self, "_drawer_floor", None)
            except Stop:
                fl = None
        pushed = False
        if fl is not None:
            Fl = fl[3]; c = Fl[:, :2].mean(0)
            xmin, xmax = float(Fl[:, 0].min()), float(Fl[:, 0].max()); ymin, ymax = float(Fl[:, 1].min()), float(Fl[:, 1].max())
            try:                                               # the cabinet body: a tall wall right beside one side of the visible floor
                P = rt.world_points(); T = P[(P[:, 2] > fr["table"] + 0.10) & (P[:, 2] < fr["table"] + 0.35)]
                sides = {
                    (1.0, 0.0):  int(((T[:, 0] > xmax) & (T[:, 0] < xmax + 0.12) & (T[:, 1] > ymin) & (T[:, 1] < ymax)).sum()),
                    (-1.0, 0.0): int(((T[:, 0] < xmin) & (T[:, 0] > xmin - 0.12) & (T[:, 1] > ymin) & (T[:, 1] < ymax)).sum()),
                    (0.0, 1.0):  int(((T[:, 1] > ymax) & (T[:, 1] < ymax + 0.12) & (T[:, 0] > xmin) & (T[:, 0] < xmax)).sum()),
                    (0.0, -1.0): int(((T[:, 1] < ymin) & (T[:, 1] > ymin - 0.12) & (T[:, 0] > xmin) & (T[:, 0] < xmax)).sum()),
                }
            except Exception:
                sides = {(1.0, 0.0): 0, (-1.0, 0.0): 0, (0.0, 1.0): 0, (0.0, -1.0): 0}
            u = np.asarray(max(sides, key=sides.get)); st.update(axis=_round4(u), tall_sides={str(k): v for k, v in sides.items()})
            L_ = (xmax - xmin) if abs(u[0]) > 0.5 else (ymax - ymin); st["floor_len"] = round(L_, 3)
            front = c - u * (L_ / 2 + 0.015)
            pp = F.DRAWER_CLOSE["push"]; z = fr["table"] + pp["face_dz"]
            # push at the HANDLE, at the handle's height (a lower push can travel without resistance), and treat zero handle
            # displacement as the wrong-axis signal [container-slide-axis-toward-fixture-body]
            zf = float(fl[2]); z = zf + 0.045                      # the pulled-out drawer's front panel, just above its floor
            h0 = None; hprompt = None                               # the OPEN drawer's own handle: at the drawer's height (the cabinet
            for hp in (f"the {which} drawer handle", "the handle of the open drawer", "the gray drawer handles"):   # body's handles sit higher)
                hd = self._seg(prompt=hp)
                if hd is None:
                    continue
                h = list(hd["world_xyz"])
                if h[2] < zf + 0.09 and np.hypot(h[0] - front[0], h[1] - front[1]) < 0.08:
                    h0, hprompt = h, hp; break
                st.setdefault("handles_rejected", []).append({"prompt": hp, "xyz": _round4(h), "why": "too high" if h[2] >= zf + 0.09 else "far from the drawer front (%.0f cm)" % (np.hypot(h[0] - front[0], h[1] - front[1]) * 100)})
            if h0 is not None:
                front = np.asarray([h0[0], h0[1]]); st["push_from"] = "handle"; st["handle0"] = _round4(h0)
                z = max(h0[2] - 0.025, zf + 0.003)              # engage the handle bar's FRONT FACE, just below its centre [10_swap_t3]
                st["push_z"] = round(z, 4)
            axes = [u, np.asarray([-u[1], u[0]]), np.asarray([u[1], -u[0]])]
            travel = max(pp["travel"], L_ + 0.04)                   # the open length plus margin: one push can close it fully
            total = 0.0; closed_ = False
            st["open_len"] = [round(L_, 3)]
            for k_, ax in enumerate(axes):
                if closed_:
                    break
                segs = 0
                while segs < 3:                                     # repeat along the same axis while the handle keeps moving
                    segs += 1                                       # (one push can leave the drawer a few cm open)
                    st["variant"].append(("push_axis" if k_ == 0 else "push_axis_rotated") + ("" if segs == 1 else f"_seg{segs}"))
                    back = pp["back_off"]
                    try:
                        occ_s = P.occupancy(self._map(), [front[0] - ax[0] * back, front[1] - ax[1] * back])   # something stands behind the start point: start right at the handle
                        if occ_s is not None and occ_s > 150:
                            back = 0.02; st.setdefault("start_blocked", []).append({"occ": int(occ_s), "back_off": back})
                    except Exception:
                        pass
                    yaw_h = float(np.clip(np.arctan2(ax[1], ax[0]), -1.57, 1.57))   # fingers side by side ACROSS the
                    self.move([front[0] - ax[0] * back, front[1] - ax[1] * back, fr["table"] + 0.28], 1, max_steps=60)   # push axis: the closed gripper pushes as a flat pad
                    pp_ = pp.get("pitch") or 0.0
                    if pp_ and ax[1] >= 0.7:
                        pitch_p = float(pp_ if ax[1] > 0 else -pp_)   # an upright hand's housing would meet the handle bar of the drawer above (proud of the
                        st["variant"].append("push_pitched")          # face) before this drawer is home: tilt the hand so the fingertips lead and the housing
                        st["push_pitch"] = round(pitch_p, 3)          # trails behind (pitch is only available about the world x axis: slide axis along y)
                        def _tool_axis():                             # tool axis and closing axis of the gripper in the world frame
                            q_ = self.state()["robot0_eef_quat"]; from scipy.spatial.transform import Rotation as _R
                            Rm = _R.from_quat([q_[0], q_[1], q_[2], q_[3]]).as_matrix(); return Rm[:, 2], Rm[:, 1]
                        tgt_p = [front[0] - ax[0] * back, front[1] - ax[1] * back, z]; hov_p = [tgt_p[0], tgt_p[1], fr["table"] + 0.28]
                        for try_ in range(2):
                            if ax[1] > 0:
                                self.step("move_pose", xyz=hov_p, target_pitch=pitch_p, target_yaw=0.0, gripper=1, step_clip=0.012, max_steps=140)
                                self.step("move_pose", xyz=hov_p, target_pitch=pitch_p, target_yaw=yaw_h, gripper=1, step_clip=0.012, max_steps=140)
                                self.step("move_to", xyz=tgt_p, gripper=1, max_steps=80, step_clip=0.012)
                            else:
                                self.step("move_pose", xyz=tgt_p, target_pitch=pitch_p, target_yaw=yaw_h, gripper=1, step_clip=0.01, max_steps=160)
                            try:
                                ta, ca = _tool_axis(); e = self.eef(); derr = float(np.hypot(e[0] - tgt_p[0], e[1] - tgt_p[1]))   # check the reached pose; retry once from the hover
                                ok_ = float(ta[0] * ax[0] + ta[1] * ax[1]) > 0.30 and derr < 0.04 and abs(e[2] - tgt_p[2]) < 0.07
                                st.setdefault("push_pose", []).append({"target": _round4(tgt_p), "eef": _round4(list(e)), "tool_axis": _round4(ta.tolist()), "close_axis": _round4(ca.tolist()), "ok": bool(ok_), "derr": round(derr, 3)})
                            except Exception as ex:
                                st.setdefault("push_pose", []).append(str(ex)[:60]); ok_ = True
                            if ok_:
                                break
                            if try_ == 1:
                                st["variant"].append("push_pitch_imperfect")   # the second try is still off: push with whatever tilt was reached
                                self.step("move_to", xyz=tgt_p, gripper=1, max_steps=60, step_clip=0.012)
                                break
                            self.move(hov_p, 1, max_steps=80)
                            self.step("move_pose", xyz=hov_p, target_pitch=0.0, target_yaw=0.0, gripper=1, step_clip=0.012, max_steps=120)
                    else:
                        self.step("move_to", xyz=[front[0] - ax[0] * back, front[1] - ax[1] * back, z], gripper=1, max_steps=60, step_clip=0.015, target_yaw=yaw_h)
                    self.step("move_to", xyz=[front[0] + ax[0] * travel, front[1] + ax[1] * travel, z], gripper=1, max_steps=pp["max_steps"] + 60, step_clip=pp["step_clip"], target_yaw=yaw_h)
                    # (fingers across the push axis: with the default yaw one finger leads the other along the bar and an off-centre contact spins the wrist off the bar's end)
                    st.setdefault("push_end_eef", []).append(_round4(list(self.eef())))
                    e = self.eef(); self.step("move_to", xyz=[e[0], e[1], fr["table"] + 0.28], gripper=1, max_steps=40)
                    pushed = True
                    L_rem = self._open_len(which, ax, fr); st.setdefault("open_len", []).append(None if L_rem is None else round(L_rem, 3))
                    if L_rem is not None and L_rem < F.DRAWER_CLOSE.get("closed_len", 0.04):   # the visible floor is gone: closed (the handle
                        closed_ = True; break                                                   # re-detection can lose the bar behind the hand, so the floor is checked first)
                    if L_rem is not None and segs < 3 and len(st["open_len"]) >= 2 and st["open_len"][-2] is not None and st["open_len"][-2] - L_rem >= 0.02:
                        front = front + ax * (st["open_len"][-2] - L_rem); continue   # still closing along this axis: push again from the new front
                    if h0 is None:
                        break
                    hd2 = self._seg(prompt=hprompt); h1 = list(hd2["world_xyz"]) if hd2 is not None else None
                    if h1 is not None and abs(h1[2] - h0[2]) > 0.04:      # a different handle (cabinet body): no evidence
                        h1 = None
                    moved = float(np.hypot(h1[0] - h0[0], h1[1] - h0[1])) if h1 is not None else None
                    if moved is not None:
                        total += moved; h0 = h1; front = np.asarray([h1[0], h1[1]])
                    st["handle_moved_cm"] = round(total * 100, 1) if h1 is not None or total else None
                    if moved is None or moved < 0.02:
                        break                                       # stopped: closed, or nothing moved on this axis
                if closed_ or h0 is None or total > 0.02 or (st["open_len"][-1] is not None and st["open_len"][0] - st["open_len"][-1] > 0.03):
                    break                                           # something moved on this axis: do not rotate
            if not closed_ and h0 is not None and 0.02 < total < L_ - 0.02:         # (the handle push stalled partway, the wrist
                st["variant"].append("panel_push_open")               # yawing off the bar's end): finish with the OPEN gripper, fingers across
                ax = axes[0]; zp = zf + 0.045                         # the push axis, both fingertips flat on the drawer's front panel
                yaw_p = float(np.clip(np.arctan2(ax[1], ax[0]), -1.57, 1.57))
                self.move([front[0] - ax[0] * 0.05, front[1] - ax[1] * 0.05, fr["table"] + 0.28], -1, max_steps=60)
                if (pp.get("pitch") or 0.0) and ax[1] >= 0.7:        # same tilt for the open-gripper panel push (+y only)
                    self.step("move_pose", xyz=[front[0] - ax[0] * 0.05, front[1] - ax[1] * 0.05, zp], target_pitch=float(pp["pitch"] if ax[1] > 0 else -pp["pitch"]), target_yaw=yaw_p, gripper=-1, step_clip=0.01, max_steps=160)
                else:
                    self.step("move_to", xyz=[front[0] - ax[0] * 0.05, front[1] - ax[1] * 0.05, zp], gripper=-1, max_steps=60, step_clip=0.015, target_yaw=yaw_p)
                self.step("move_to", xyz=[front[0] + ax[0] * 0.15, front[1] + ax[1] * 0.15, zp], gripper=-1, max_steps=pp["max_steps"], step_clip=pp["step_clip"], target_yaw=yaw_p)
                e = self.eef(); self.step("move_to", xyz=[e[0], e[1], fr["table"] + 0.28], gripper=-1, max_steps=40)
                hd3 = self._seg(prompt=hprompt); h3 = list(hd3["world_xyz"]) if hd3 is not None else None
                if h3 is not None and abs(h3[2] - h0[2]) <= 0.04:
                    total += float(np.hypot(h3[0] - h0[0], h3[1] - h0[1])); st["handle_moved_cm"] = round(total * 100, 1); st["panel_push_cm"] = round(float(np.hypot(h3[0] - h0[0], h3[1] - h0[1])) * 100, 1)
        if not (st.get("open_len") and st["open_len"][-1] is not None and st["open_len"][-1] < F.DRAWER_CLOSE.get("closed_len", 0.04)) and (st.get("handle_moved_cm") or 0) < 8.0:   # the push did not close it: learned close skill [10_task_t3]
            d = F.DRAWER_CLOSE["doubled"]; st["variant"].append("close_doubled")      # (skipped after a push that moved the handle >= 8 cm:
            self.step("pi0_doubled", prompt=d["prompt"].format(which=which), max_chunks=d["max_chunks"])   # the VLA skill could re-grasp the placed object)
        rt.done.append(gi)
        raise Stop("not_terminated", f"the {which} drawer {'push and ' if pushed else ''}close skill ran but the task did not terminate: re-perceive and continue")


_orig_register = libero_toolkit.LiberoToolkit._register_libero_tools


def _register(self):
    """replacement for LiberoToolkit._register_libero_tools: registers the base tools, then adds the chunk tools on top."""
    _orig_register(self)
    rt = Runtime(self)
    g = ChunkExecutor(self, rt)
    self._chunkact = g
    for name in ("pi0_pick", "pi0_doubled", "segment", "back_project", "move_to", "move_pose"):
        if name in self._tools:
            rt.orig[name] = self._tools[name][1]

    def approach_tool(**kw):
        return g.approach(**kw)

    def finish_tool(**kw):
        return g.verify_and_finish()
    readonly(approach_tool); readonly(finish_tool)     # the chunks capture env state per step themselves
    self.add_tool("approach", APPROACH_SPEC, approach_tool)
    self.add_tool("verify_and_finish", FINISH_SPEC, finish_tool)


libero_toolkit.LiberoToolkit._register_libero_tools = _register
