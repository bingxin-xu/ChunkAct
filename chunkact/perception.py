"""Geometric perception routines used INSIDE a chunk, where no LLM looks at the image.
They read the per-step world maps the toolkit already dumps (agentview_world_high.npz / wrist_world_high.npz) and no
task-specific file. Their window sizes are implementation parameters of the routines, not knowledge taken from any
memory."""
import numpy as np

REFINE_R, REFINE_MIN_N, REFINE_MAX_EXTENT = 0.05, 150, 0.10   # wrist refinement: search radius (m), minimum points, largest object extent accepted (m)
PAD, LIFT, MIN_N = 12, 0.006, 200                              # footprint: ring width around the mask box (px), height above the surface (m), minimum points


def footprint(W, box):
    """centre of an object's footprint and the height of the surface it stands on.
    W: agentview world map (H x W x 3, metres); box: [x1, y1, x2, y2] pixels of the object's mask.
    -> (cx, cy, z_surface, n_points) or None.  z_surface = 20th height percentile in a 12 px ring around the box;
    centre = midpoint of the 5th..95th percentile extent of the points inside the box standing >= 6 mm above it."""
    try:
        W = np.asarray(W, dtype=float)
        if W.ndim != 3 or W.shape[2] != 3 or not box or len(box) != 4:
            return None
        H, Wd = W.shape[:2]
        x1, y1, x2, y2 = [int(round(float(v))) for v in box]
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(Wd - 1, x2), min(H - 1, y2)
        if x2 - x1 < 4 or y2 - y1 < 4:
            return None
        P = W[y1:y2 + 1, x1:x2 + 1].reshape(-1, 3); P = P[np.isfinite(P).all(1)]
        ring = np.concatenate([W[max(0, y1 - PAD):y1, x1:x2 + 1].reshape(-1, 3), W[y2 + 1:min(H, y2 + 1 + PAD), x1:x2 + 1].reshape(-1, 3),
                               W[y1:y2 + 1, max(0, x1 - PAD):x1].reshape(-1, 3), W[y1:y2 + 1, x2 + 1:min(Wd, x2 + 1 + PAD)].reshape(-1, 3)])
        ring = ring[np.isfinite(ring).all(1)]
        if len(P) < MIN_N:
            return None
        zt = float(np.percentile(ring[:, 2], 20)) if len(ring) else float(np.percentile(P[:, 2], 5))
        O = P[P[:, 2] > zt + LIFT]
        if len(O) < MIN_N:
            O = P
        lo, hi = np.percentile(O[:, :2], 5, axis=0), np.percentile(O[:, :2], 95, axis=0)
        c = (lo + hi) / 2
        return float(c[0]), float(c[1]), zt, int(len(O))
    except Exception:
        return None


def refine(W, xy, eef_z):
    """wrist refinement: median xy of the points under the gripper (within REFINE_R, 1-25 cm above the local surface,
    >= 5 cm below the fingers) and their xy extent; None when too few points."""
    P = np.asarray(W, dtype=np.float64).reshape(-1, 3); P = P[np.isfinite(P).all(1)]
    d = np.hypot(P[:, 0] - xy[0], P[:, 1] - xy[1])
    near = P[d < 0.15]
    if len(near) < 500:
        return None
    zs = float(np.percentile(near[:, 2], 20))
    m = (d < REFINE_R) & (P[:, 2] > zs + 0.01) & (P[:, 2] < min(zs + 0.25, eef_z - 0.05))
    if int(m.sum()) < REFINE_MIN_N:
        return None
    Q = P[m]
    lo, hi = np.percentile(Q[:, :2], 5, 0), np.percentile(Q[:, :2], 95, 0)
    return np.median(Q[:, :2], 0).tolist(), int(m.sum()), float(max(hi - lo))


def occupancy(W, xy, r=0.04):
    """number of world points standing above the local surface within r of xy (None: not enough context)."""
    P = np.asarray(W, dtype=float).reshape(-1, 3); P = P[np.isfinite(P).all(1)]
    d = np.hypot(P[:, 0] - xy[0], P[:, 1] - xy[1])
    near = P[d < 0.15]
    if len(near) < 300:
        return None
    zs = float(np.percentile(near[:, 2], 20))
    return int(((d < r) & (P[:, 2] > zs + 0.012) & (P[:, 2] < zs + 0.25)).sum())


def centroid_near(P, xy, r, zlo, zhi, min_n=300):
    """centroid of the points within r (xy) of xy and zlo < z < zhi -> ([x, y, z], n) or None."""
    d = np.linalg.norm(P[:, :2] - np.asarray(xy[:2], dtype=float), axis=1)
    m = (d < r) & (P[:, 2] > zlo) & (P[:, 2] < zhi)
    if int(m.sum()) < min_n:
        return None
    c = P[m].mean(0)
    return [float(c[0]), float(c[1]), float(c[2])], int(m.sum())


def footprint_extent(W, box):
    """xy extent (lo, hi) of the raised points inside a mask box (2nd..98th percentile) -> (lo[2], hi[2]) or None."""
    try:
        W = np.asarray(W, dtype=float); H, Wd = W.shape[:2]
        x1, y1, x2, y2 = [int(round(float(v))) for v in box]
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(Wd - 1, x2), min(H - 1, y2)
        P = W[y1:y2 + 1, x1:x2 + 1].reshape(-1, 3); P = P[np.isfinite(P).all(1)]
        if len(P) < MIN_N:
            return None
        zt = float(np.percentile(P[:, 2], 5)); O = P[P[:, 2] > zt + LIFT]
        if len(O) < MIN_N:
            O = P
        return np.percentile(O[:, :2], 2, axis=0), np.percentile(O[:, :2], 98, axis=0)
    except Exception:
        return None


def disc_centre(W, box, border=6):
    """centre of a round flat object (plate) whose mask is cut by the image border: the diameter is taken from the extent
    ACROSS the cut direction (not clipped) and the centre is placed half a diameter from the visible far edge.
    W: agentview world map; box: mask box [x1, y1, x2, y2].  -> (cx, cy) or None (None when the box does not touch a border)."""
    try:
        W = np.asarray(W, dtype=float); H, Wd = W.shape[:2]
        x1, y1, x2, y2 = [int(round(float(v))) for v in box]
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(Wd - 1, x2), min(H - 1, y2)
        sides = [x1 <= 4, x2 >= Wd - 5, y1 <= 4, y2 >= H - 5]
        if not any(sides):
            return None
        P = W[y1:y2 + 1, x1:x2 + 1].reshape(-1, 3); P = P[np.isfinite(P).all(1)]
        zt = float(np.percentile(P[:, 2], 5)); O = P[P[:, 2] > zt + LIFT]
        if len(O) < MIN_N:
            O = P
        c = (np.percentile(O[:, :2], 5, axis=0) + np.percentile(O[:, :2], 95, axis=0)) / 2
        B = []                                           # world points of the mask at the cut border(s)
        if sides[0]: B.append(W[y1:y2 + 1, x1:x1 + border].reshape(-1, 3))
        if sides[1]: B.append(W[y1:y2 + 1, x2 - border + 1:x2 + 1].reshape(-1, 3))
        if sides[2]: B.append(W[y1:y1 + border, x1:x2 + 1].reshape(-1, 3))
        if sides[3]: B.append(W[y2 - border + 1:y2 + 1, x1:x2 + 1].reshape(-1, 3))
        B = np.concatenate(B); B = B[np.isfinite(B).all(1)]; B = B[B[:, 2] > zt + LIFT]
        if len(B) < 20:
            return None
        u = B[:, :2].mean(0) - c; n = float(np.linalg.norm(u))
        if n < 1e-3:
            return None
        u = u / n; v = np.array([-u[1], u[0]])
        s_ = (O[:, :2] - c) @ u; t_ = (O[:, :2] - c) @ v
        D = float(np.percentile(t_, 98) - np.percentile(t_, 2))            # diameter across the cut direction
        cs = float(np.percentile(s_, 2)) + D / 2.0                          # centre along the cut direction, from the visible far edge
        if not (0.0 <= cs < 0.06):                                          # the completion can only move the centre toward the border
            return None
        c2 = c + u * cs
        return float(c2[0]), float(c2[1])
    except Exception:
        return None


def top_view_centre(P, eef, r=0.15, below=(0.035, 0.14), slab=0.025, min_n=300):
    """centre of a HELD object from the wrist camera's world points (top-down view, no side-visibility bias): the points within
    r (xy) of the gripper and 3.5-14 cm below it; the top `slab` of them is the object's rim / top face, whose xy bounding-box
    centre is returned -> ([x, y, z_top], n) or None."""
    e = np.asarray(eef[:3], dtype=float)
    d = np.linalg.norm(P[:, :2] - e[:2], axis=1)
    Q = P[(d < r) & (P[:, 2] < e[2] - below[0]) & (P[:, 2] > e[2] - below[1])]
    if len(Q) < min_n:
        return None
    top = Q[Q[:, 2] > Q[:, 2].max() - slab]
    if len(top) < min_n // 3:
        return None
    lo, hi = np.percentile(top[:, :2], 2, 0), np.percentile(top[:, :2], 98, 0)
    c = (lo + hi) / 2.0
    return [float(c[0]), float(c[1]), float(Q[:, 2].max())], int(len(top))


def open_side(P, xyz, r_in=0.05, r_out=0.12, shift=0.04):
    """xy shift toward the most open side of a target: among 8 directions, the annulus sector with the fewest points
    higher than the target's base (fixture walls, handles, neighbouring objects)."""
    dx, dy = P[:, 0] - xyz[0], P[:, 1] - xyz[1]
    d = np.hypot(dx, dy)
    m = (d > r_in) & (d < r_out) & (P[:, 2] > xyz[2] - 0.02)
    if m.sum() < 20:
        return None
    ang = np.arctan2(dy[m], dx[m])
    dirs = np.linspace(-np.pi, np.pi, 8, endpoint=False)
    counts = [int(((ang >= a - np.pi / 8) & (ang < a + np.pi / 8)).sum()) for a in dirs]
    a = dirs[int(np.argmin(counts))]
    return [float(shift * np.cos(a)), float(shift * np.sin(a))]


def table_blobs(W, table, z_lo=0.012, z_hi=0.20, min_px=400, x_lim=(-0.45, 0.35), step=2):
    """connected table-top blobs in the agentview world map: points z_lo..z_hi above the table, 8-connected in the image
    (sub-sampled by `step`) -> list of dicts {xy, extent, height, px} sorted by size.  Touching objects merge into one blob."""
    W = np.asarray(W, dtype=np.float64)[::step, ::step]
    fin = np.isfinite(W).all(-1); z = W[..., 2]
    m = fin & (z > table + z_lo) & (z < table + z_hi) & (W[..., 0] > x_lim[0]) & (W[..., 0] < x_lim[1])
    try:
        from scipy import ndimage
        lab, n = ndimage.label(m, structure=np.ones((3, 3), dtype=int))
    except Exception:                                   # numpy fallback: iterative min-label propagation (8-neighbourhood)
        lab = np.where(m, np.arange(m.size).reshape(m.shape) + 1, 0)
        for _ in range(400):
            nb = lab.copy()
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    sh = np.roll(np.roll(lab, dy, 0), dx, 1); sh = np.where(sh > 0, sh, np.iinfo(lab.dtype).max)
                    nb = np.where(m & (sh < nb), sh, nb)
            if np.array_equal(nb, lab):
                break
            lab = nb
        n = len(np.unique(lab[m]))
    out = []
    for i in np.unique(lab[m]):
        sel = lab == i
        if int(sel.sum()) * step * step < min_px:
            continue
        P = W[sel]; cxy = P[:, :2].mean(0)
        out.append({"xy": [float(cxy[0]), float(cxy[1])], "extent": float(max(np.ptp(P[:, 0]), np.ptp(P[:, 1]))),
                    "height": float(np.percentile(P[:, 2], 95) - table), "px": int(sel.sum()) * step * step})
    return sorted(out, key=lambda b: -b["px"])
