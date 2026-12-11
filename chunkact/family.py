"""Chunk parameter table: values taken from the TASK-FAMILY cards of the official Harness VLA memory
(RPent memory/libero/GPT_5.5_xhigh/task-family/task-family_libero_<suite>_<task|swap>_t<k>.md, cited as
[suite_kind_tk]) on top of the global cards and the operating guides (cited as SG / PG / EC, see executor.SOURCES).  The "magic numbers" in the cards carry bands,
the value here is the midpoint of the band or the value most cards agree on.  Absolute scene coordinates in the cards are
never used (the cards themselves say "do not cache"); only relative heights, step sizes, prompts, budgets and offsets."""

# ---- pre-position: eef z ABOVE THE OBJECT'S TOP SURFACE (anchor), by held-object class ------------------------------
# cards: groceries at eef z 0.18 over a low (0.0) table with can/box tops at 0.05-0.08 [object_task_t1, object_swap_t0,
# t4, t5, t6, t7, t8, object_task_t7, t9]; boxes in the living room 0.56-0.60 over tops ~0.48 [10_swap_t1, 10_swap_t7];
# kitchen bowls 1.06-1.08 over rims ~0.96 [spatial_swap_t2, swap_t7, swap_t8, task_t2, task_t6]; cabinet-top bowl 1.25
# over ~1.17 [spatial_task_t7, swap_t9]; mug 1.06 [10_task_t5]; cream cheese 1.12 [goal_swap_t6]; wine bottle 1.08-1.15
# [goal_task_t6, task_t8]; moka pot ~15 cm above [10_swap_t2].
# The SG guide value (15-20 cm above the anchor, midpoint 0.175) is the HIGHER of the two sources and is kept for every class.
PRE_DZ = {"bowl": 0.175, "box": 0.175, "can": 0.175, "tall": 0.175, "cup": 0.175, "pot": 0.175, "plate": 0.175, "other": 0.175}
PRE_MIN_ABOVE_TABLE = 0.15          # never lower than this over the table top (cards: 0.17-0.18 low table, 1.055+ kitchen)

# ---- pi0_pick budgets / prompts by class -----------------------------------------------------------------------------
PICK = {
    # max_chunks: bowls 12-20 [spatial_*]; boxes 12-20 [object_*, 10_*]; cans 14-20 [10_swap_t0, 10_task_t1, object_task_t1];
    # bottles/cartons 20 [object_task_t3, t4, t5, t8, goal_task_t8]; mugs 8-10, "reissue rather than extend" [10_swap_t4,
    # swap_t6, task_t4, task_t5]; moka pot 24 from a vertical wrist [10_swap_t2]; plate (push task) 14 [goal_swap_t5].
    "bowl":  {"prompt": "pick up the {phrase}", "max_chunks": 16, "lift": 0.05, "firm": 8},
    "box":   {"prompt": "pick up the {phrase}", "max_chunks": 16, "lift": 0.05, "firm": 8},
    "can":   {"prompt": "pick up the {phrase}", "max_chunks": 16, "lift": 0.05, "firm": 5},     # cans: firm <= 5 steps [10_swap_t0]
    "tall":  {"prompt": "pick up the {phrase}", "max_chunks": 20, "lift": 0.05, "firm": 8},
    "cup":   {"prompt": "grasp the {phrase}",   "max_chunks": 10, "lift": 0.05, "firm": 8},
    "pot":   {"prompt": "pick up the {phrase}", "max_chunks": 24, "lift": 0.05, "firm": 6},
    "plate": {"prompt": "pick up the {phrase}", "max_chunks": 14, "lift": 0.025, "firm": 8},
    "other": {"prompt": "pick up the {phrase}", "max_chunks": 16, "lift": 0.05, "firm": 8},
}
# retries (second attempt) by class
RETRY = {
    "cup":  [{"prompt": "grasp the {phrase}", "max_chunks": 10, "rim_bias": 0.045},           # eef_y = mug_y + 0.045 forces the rim hook [10_swap_t6]
             {"prompt": "grasp the {phrase} by the handle", "max_chunks": 15}],                 # [10_task_t6, 10_swap_t4]
    "bowl": [{"prompt": "pick up the {phrase}", "max_chunks": 16, "open_side": True}],         # pre-position toward the open side [spatial_swap_t3] + global card
    "tall": [{"prompt": "grasp the {phrase}", "max_chunks": 24}],                              # spatial-qualified / longer repick [goal_swap_t9, goal_task_t6]
    "*":    [{"prompt": "pick up the {phrase}", "max_chunks": 14}],                            # grasp-only retry, moderate budget [goal_task_t6]
}
SIDE_PICK = {                       # bowl crowded by an open drawer front: pitched side pre-position + side prompt [goal_swap_t3]
    "prompt": "pick up the {phrase} from the side", "max_chunks": 16, "lift": 0.04,
    "pose": {"z_above_table": 0.16, "pitch": 0.45, "yaw": 0.2, "step_clip": 0.008, "max_steps": 180},
}
# elevated sources (object standing on a stove / cabinet top / inside a drawer): relation prompt first, full task language second
# [spatial_task_t7: "pick up the black bowl on the cabinet" 20; spatial_task_t6/t9: "... on the stove" 16-20;
# spatial_task_t3/t4: full task language 20-30 from a lower pose; spatial_swap_t4: drawer bowl = full language 30]
ELEVATED = {"stove": {"max_chunks": 20, "retry_full": 24}, "cabinet": {"max_chunks": 20, "retry_full": 24}, "drawer": {"full_first": True, "max_chunks": 30}}

# ---- carry heights (eef z) by frame and receptacle -------------------------------------------------------------------
# KITCHEN: plate 1.08-1.12 [spatial_*], stove 1.06-1.20 [10_swap_t2, EC], cabinet top 1.18-1.22 [goal_swap_t2, swap_t4],
# drawer interior 1.17-1.25 [goal_swap_t3, 10_task_t3], rack staging 1.28 [goal_task_t9], caddy 1.21 [10_swap_t5, task_t5],
# bowl-as-receptacle 1.10 [goal_swap_t6].  LIVING: basket 0.62-0.72 [10_swap_t0/t1/t7, task_t0/t1/t7], plate (mugs) 0.70-0.72
# [10_swap_t4, task_t4], pudding beside plate 0.60-0.64 [10_swap_t6].  OBJECT: box 0.20, can 0.18-0.20, bottle 0.22-0.27
# [object_*].  Where the EC guide value is higher than the card value, the higher one is used.
CARRY = {
    "KITCHEN": {"plate": 1.10, "stove": 1.20, "cabinet": 1.30, "drawer": 1.30, "rack": 1.28, "caddy": 1.21, "bowl": 1.10, "other": 1.12},
    "LIVING":  {"basket": 0.72, "plate": 0.72, "other": 0.72},
    "OBJECT":  {"basket": 0.22, "other": 0.22},
}
TALL_OBJECT_CARRY = 0.30            # SG guide: tall bottles in the OBJECT frame carry at 0.30 and release without descending
PAN_GRASP = {"z_lo": 0.005, "z_hi": 0.08, "d_lo": 0.06, "d_hi": 0.22, "z_floor": 0.02}   # frypan handle: 2-3 cm over the table, 6-20 cm from the mask centroid; close at 2 cm
PAN_PLACE = {"origin_from_body": -0.07, "origin_past_burner": 0.0}   # frying pan onto the stove: where the pan body must end up relative to the burner, along the handle direction
POT_HANG = 0.14                     # moka pot held by the body hangs ~0.14 below the eef [10_swap_t2]
# scripted shoulder pinch of a standing wine bottle: search cylinder for its points, hover and closing heights above the table,
# accepted finger gap, and the clearance its hanging bottom needs during the carry
BOTTLE_GRASP = {"enabled": True, "scripted": True, "cyl_r": 0.05, "z_lo": 0.05, "z_hi": 0.17, "min_pts": 40, "hover": 0.30, "z_close": 0.125,
                "tries": 3, "stall_tol": 0.03, "gap_min": 0.012, "gap_max": 0.055, "carry_clear": 0.06, "carry_clear_table": 0.12,
                "receptacles": ("bowl", "plate")}
MIN_GAP = {"pot": 0.015}            # a moka-pot gap ~0.012 = only the cap knob, it slips [10_task_t8]; good 0.016-0.024
BOOK_HANG = 0.13                    # standing book hangs ~0.13 below the eef [10_swap_t5]

# ---- placement -------------------------------------------------------------------------------------------------------
TABLE_OBJECT = {"classes": ("box", "can", "bowl"), "max_above_table": 0.12}   # small table objects: planner pixels that back-project higher than this lie on a fixture, not the object
TABLE_MASK_FRAC = 0.20              # a SAM3 point mask larger than 20 % of the image is the table / background
CARRY_REGRASP = 2                   # re-locate and re-pick inside the chunk after lost_in_carry / lost_in_descent, up to 2x
PLATE_LOOSE = {"gap": 0.009, "max": 2, "setdown_dz": 0.03}   # plate after the lift: gap > 0.009 = loose / tilted hold (flat pinch ~0.006), set down and re-pick up to 2x
RELOCATE = {"along": (-0.03, 0.24), "lat": 0.18, "shift": 0.22, "hover_dz": 0.175}   # object in a drawer's travel path: path extent along / across the pull axis, and how far it is moved aside
MICROWAVE_CLOSE = {"over_deg": 8.0, "max_passes": 0, "closed_deg": 3.0}   # door sweep: number of re-measured extra passes, their overshoot past closed, angle counted as closed
INSTANCE_RULE = {"same": 0.06, "margin": 0.03, "sig_tol": 0.12}   # two detections closer than 6 cm are one instance; override the planner only when the named instance is clearly (> 3 cm) nearer the reference
CUP_VIEW_BIAS = 0.025               # agentview sees only the camera-facing half of a held cup: its point centroid sits (2/pi) R ~ 2.5 cm (R ~ 4 cm) toward the camera
CUP_HANDLE_ALONG = 0.04             # a cup hanging more than 4 cm from the gripper along the fingers' closing axis is held by its handle -> centre on that axis
BOX_PINCH_MAX = 0.015               # a small box pinched between the fingers sits at the gripper centre
                                    # while the agentview centroid says 2.5-3.9 cm toward the camera; cap the estimate when the receptacle needs centring
BOWL_Y_OFFSET = 0.045               # rim-held bowl: eef_y = plate_y + 0.045 [spatial_task_t2, task_t1, task_t3, swap_t2, swap_t7, goal_swap_t8, swap_t4]
SECOND_ITEM_SHIFT = 0.03            # second object into the same basket: beside the first, away from the open front rim [10_swap_t0, 10_task_t1]
SECOND_ITEM_WEDGE = 0.04            # lateral shift of the second basket item away from the first
FIRST_ITEM_FRONT = 0.0              # x shift of the first basket item, leaving room for the second
SECOND_ITEM_BACK = 0.03             # x shift of the second basket item toward the back wall
SECOND_ITEM_STALL_DZ = 0.035        # a second basket item whose descent stalls > 3.5 cm above the first item's floor is on top of it: lift and re-wedge
SECOND_ITEM_RESTACK_TRIES = 2       # ... up to twice, 2.5 cm each, away from the first item (toward the centre when it is the wall)
DESCENT_CLIP = {"KITCHEN": 0.008, "LIVING": 0.015, "OBJECT": 0.0125}   # final descent step_clip: kitchen 0.006-0.012, living 0.015-0.02, object in between
REACH_PITCH = 0.15                  # co-vary pitch to cross a reach wall while holding [global co-vary-pitch-clears-yawed-reach-wall, 10_swap_t8]
LOADED_CLIP = {"bowl": 0.012, "cup": 0.008, "pot": 0.010, "tall": 0.012, "can": 0.015, "box": 0.020, "plate": 0.010, "other": 0.015}   # step_clip while an object is held, by class
STAGED_OPEN = (1, 2, 3, 5)          # a cup is released by opening the gripper in stages (steps per stage) so it does not tip [10_swap_t4]
RIGHT_OF_DY = 0.13                  # "to the right of the plate" = +y (image right), plate centre + 0.13 [10_swap_t6]
SETTLE = {"pi0_pick": {"max_chunks": 12, "lift": 0.05},                 # near-target repick from the low pose [spatial_task_t4/t5/t6, swap_t5/t8]
          "pi0_doubled": {"max_chunks": 20}}                            # "put the X on the plate" contact [spatial_task_t8, goal_swap_t1]
RACK = {"contact": {"max_chunks": 12}, "release_steps": 100}            # held contact onto the top slats, then release [goal_task_t9]
CADDY = {"descend_clip": 0.015, "retreat_z": 1.24}                       # [10_swap_t5]

# ---- fixtures ----------------------------------------------------------------------------------------------------------
STOVE = {
    # from the home pose: pi0_pick as a contact skill with lift disabled [goal_swap_t7, goal_task_t7];
    # after other manipulation: move near the knob (z 1.05) then pi0_doubled [10_swap_t2]
    "home_pick": {"max_chunks": 20, "lift": 999.0, "closed": 0.0},
    "knob_prompts": ["the black knob on the stove", "the black knob", "the black stove knob"], "knob_min_score": 0.10, "knob_hover_z": 1.05,
    "doubled": {"max_chunks": 20},
}
DRAWER_OPEN = {
    # top drawer: contact skill from the current pose [goal_task_t3]; lower drawers: pitched low pre-pose at the handle then
    # a spatial pull prompt [goal_task_t0]
    "top":   {"doubled": {"prompt": "open the top drawer", "max_chunks": 20}},
    "low":   {"pose": {"z": 1.025, "pitch": -1.15, "yaw": 0.95, "step_clip": 0.005, "max_steps": 180},
              "doubled": {"prompt": "pull the {which} gray drawer handle outward", "max_chunks": 35}},
    "handle_prompt": "the {which} drawer handle of the cabinet", "handles_prompt": "the gray drawer handles",
    "rounds": 2,                                                        # how often the route list is repeated
    "floor_above_table": {"top": 0.165, "middle": 0.09, "bottom": 0.02}, "floor_tol": 0.04,   # expected drawer-floor height of an OPEN drawer
    "scripted_first": True, "scripted_drawers": ("top", "middle", "bottom"),   # scripted pinch-and-pull of the handle bar before the VLA routes
    "pinch": {"pitch": -1.3, "pitch_bottom": -1.05, "yaw_off": 0.0, "pre_out": 0.12, "dz": 0.0, "in_past": 0.012, "bar_max": 0.03, "pull": 0.16,   # bar: 1.5 cm thick, 2.6 cm off the face
              "side_shift": 0.03, "pre_out_blocked": 0.08},   # an object in the approach corridor (3-20 cm out,
    "corridor_min_pts": 2500,                                           # within 12 cm beside the handle): pinch off-centre and start closer in
    "handle_above_table": {"top": 0.195, "middle": 0.1225, "bottom": 0.053},     # handle height of each drawer
    "pinch_top": {"above": 0.10, "dz": -0.005, "fwd": 0.02, "bar_max": 0.03, "pull": 0.16, "reach_tol": 0.02, "enabled": False},   # vertical pinch from above (bottom handle), off by default
    "pulled_open_min": 0.10,                                            # handle travel that counts as opened when the bar was held through the pull
    "cabinet_top_above_table": 0.225,
    "cavity_extent_max": 0.40,                                          # a larger "cavity" is not a drawer floor
}
DROP_NEAR_FLOOR = 0.08              # an object that leaves the gripper less than this above a drawer / basket floor counts as placed
DRAWER_PLACE = {"yaw_align": True, "align_cos": 0.7, "turn_clip": 0.012}   # turn the wrist so the gripper's closing axis lies across the drawer's slide axis before the descent
DRAWER_CLOSE = {
    # learned close skill [10_task_t3], else a closed-gripper push of the front face along the slide axis toward the
    # cabinet body at face height [10_swap_t3]
    "doubled": {"prompt": "close the {which} drawer of the cabinet", "max_chunks": 24},
    "push": {"face_dz": 0.055, "back_off": 0.06, "travel": 0.12, "step_clip": 0.022, "max_steps": 140,
             "pitch": 0.8, "closed_len": 0.04},
}
PUSH_FRONT = {"plate_r": 0.061, "gap": 0.05,                            # plate radius; gap between the stove edge and the plate
    # "push the plate to the front of the stove": rim-grasp the plate, carry it closed at z 1.02 to the knob side of the stove
    # [goal_swap_t5] + global card knob-side-front-zone
    "z": 1.02, "step_clip": 0.010, "beyond_knob": 0.05,
}
