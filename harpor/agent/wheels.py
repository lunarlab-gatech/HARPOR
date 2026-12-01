"""The host's wheel check of an articulation candidate (README.md, "Wheel test", 2026-12-01).

A wheel is a link that the physics exports treat as one (harpor.physics.mjcf.wheel_shape: a full-turn hinge whose
axle is near the horizontal, with its axle at about its radius above the object's lowest point, or round), seen with
the session's up hint as up (control/physics/config.json up, in W, which every articulation with the judge has;
without it there is no wheel check). A link that carries another full-turn link, such as a caster's fork, is not a
wheel; nor are a chair's seat and a crank.

Each wheel is measured in W about its axle a (below), on the check's own link meshes (tools.link_meshes). The
wheel's vertices are put in SECTORS sectors around the axle, and the vertex farthest from the axle in each sector is
a point of the outline. A circle fitted to those points (a second fit without the points more than FIT_TOL r off the
first circle, such as a bracket's top plate) gives the wheel's centre line, and r is the median, over the sectors, of
the largest distance from that line. The surface is measured at SAMPLES points spread evenly over it (sample), so
that the large flat faces that close a cut count as much as their area. For a point p, s is its distance along the
axle and d its distance from the centre line. A wheel is a round shape: at each s and d its surface goes all the way
around the axle, and a bracket's plate does not. So a point from INNER r to R_OUT r is on the round shape when the
wheel has points within NEAR_S r along the axle and NEAR_D r away from it (a lumpy tire's distance wanders) in at
least COVER of the sectors. The wheel's points nearer the axle than INNER r (the hub) count as the wheel, and its
width is the spread of s of its points on the round shape (2nd to 98th percentile).

The joint's axis may be tilted from the wheel's own axle, and then a cell's surface wanders along the axle around it.
So the wheel is measured about its own axle: the tread (RIM_FIT r to R_OUT r) of a tilted wheel goes up and down once
around the axle, and a fit of that wave (tilt) tilts the axle back, once from the joint's axis and once more.

Findings, each with what to do in its why:
- wheel_axis_tilted: the joint's axis is more than TILT_DEG from the wheel's own axle, so the wheel wobbles.
- wheel_off_centre: the joint's axis passes more than OFF_CENTRE r from the wheel's centre (on its centre line, in its
  middle plane), so the wheel wobbles.
- wheel_extra_surface: more than EXTRA of the wheel's area is not on the round shape (further than R_OUT r, or from
  INNER r on in a cell that is not round): plates of a bracket or a fork that turn with the wheel.
- wheel_surface_elsewhere: another link holds surface on the round shape where the wheel's own outline is short (RIM
  r to R_OUT r from the axle, more than EDGE of the width inside its sides, in a sector whose largest
  distance is under SHORT r) of more than ELSEWHERE of the wheel's area: pieces of the wheel that do not turn with it.
  Where the wheel is whole, a fork or a frame close around it is not counted. The links that move with the wheel
  (its carrier) count as the wheel.
- wheel_gap (counts false, report only): sectors whose largest distance is under SHORT r, where no other link holds
  surface on the round shape either: the reconstruction did not capture that part of the wheel, and no move of faces
  can mend it.
A wheel with fewer than MIN_VERTICES vertices, or with outline points in fewer than half the sectors, is not measured.
"""

import math

import numpy as np

SECTORS = 36
FIT_TOL = 0.1  # of r: outline points further off the first circle are left out of the second fit
NEAR_S, NEAR_D = 0.04, 0.1  # of r: the window around a point, along the axle and away from it
COVER = 0.6  # of the sectors: a cell whose surface goes this far around the axle is part of the round shape
INNER = 0.4  # of r: the wheel's faces nearer the axle (the hub) count as the wheel
R_OUT = 1.05  # of r: the wheel's faces further from the axle are outside the wheel
RIM = 0.6  # of r: another link's surface on the round shape counts from this distance on
EDGE = 0.1  # of the round part's width: another link's surface counts only this far inside its sides
OFF_CENTRE = 0.05  # of r: the joint's axis from the wheel's centre line
EXTRA = 0.08  # of the wheel's surface, not on the round shape (good wheels of the GTMI exports: up to 4.2%)
ELSEWHERE = 0.02  # of the wheel's area, on the round shape where the wheel has a gap, but in another link
SHORT = 0.9  # of r: a sector whose largest distance is under this is short
RIM_FIT = 0.85  # of r: the tread whose tilt gives the wheel's own axle starts at this distance
TILT_DEG = 5.0  # the joint's axis from the wheel's own axle, at most
MIN_VERTICES = 50
SAMPLES = 20000  # points on the wheel's surface; another link's surface near it is sampled as densely


def faces(vertices, triangles):
    """(centres, areas, unit normals) of a triangle mesh's faces."""
    tri = np.asarray(vertices, float)[np.asarray(triangles, int)]
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    double = np.linalg.norm(cross, axis=1)
    return tri.mean(axis=1), 0.5 * double, cross / np.maximum(double, 1e-30)[:, None]


def basis(axis):
    """(a, e1, e2): the unit axle and two unit vectors at right angles to it and to each other."""
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    e1 = np.cross(a, [1.0, 0.0, 0.0] if abs(a[0]) < 0.9 else [0.0, 1.0, 0.0])
    e1 /= np.linalg.norm(e1)
    return a, e1, np.cross(a, e1)


def circle(points):
    """(centre, radius) of the least-squares circle through 2D points (x^2 + y^2 + D x + E y + F = 0)."""
    A = np.c_[points, np.ones(len(points))]
    (D, E, F), *_ = np.linalg.lstsq(A, -(points ** 2).sum(axis=1), rcond=None)
    centre = -0.5 * np.array([D, E])
    return centre, math.sqrt(max(float(centre @ centre - F), 0.0))


def sector(rel):
    """The sector of each 2D point relative to the centre, 0 to SECTORS - 1, counted from -e1 toward -e2."""
    return ((np.arctan2(rel[:, 1], rel[:, 0]) + math.pi) / (2 * math.pi) * SECTORS).astype(int) % SECTORS


def sector_max(uv, centre):
    """Per sector around centre: the largest distance of the 2D points, and the index of that point (-1 for none)."""
    rel = uv - centre
    dist, k = np.hypot(rel[:, 0], rel[:, 1]), sector(rel)
    best, at = np.zeros(SECTORS), np.full(SECTORS, -1)
    for j in range(SECTORS):
        idx = np.flatnonzero(k == j)
        if len(idx):
            at[j] = idx[np.argmax(dist[idx])]
            best[j] = dist[at[j]]
    return best, at


def sample(vertices, triangles, n, rng):
    """n points spread evenly over a triangle mesh's surface (by area), so that a large face counts as much as its area."""
    V, F = np.asarray(vertices, float), np.asarray(triangles, int)
    _, area, _ = faces(V, F)
    if n <= 0 or area.sum() <= 0:
        return np.zeros((0, 3))
    idx = rng.choice(len(F), size=n, p=area / area.sum())
    u, v = rng.random(n), rng.random(n)
    flip = u + v > 1
    u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
    tri = V[F[idx]]
    return tri[:, 0] + u[:, None] * (tri[:, 1] - tri[:, 0]) + v[:, None] * (tri[:, 2] - tri[:, 0])


def outline(V, o, a):
    """(centre in the plane of e1 and e2, r, the sectors' largest distances) of the vertices V about the axle a through
    o (see the module docstring), or None with outline points in fewer than half the sectors."""
    _, e1, e2 = basis(a)
    uv = np.c_[(V - o) @ e1, (V - o) @ e2]
    best, at = sector_max(uv, np.zeros(2))
    if (at >= 0).sum() < SECTORS / 2:
        return None
    rim = uv[at[at >= 0]]
    centre, radius = circle(rim)
    keep = np.abs(np.hypot(*(rim - centre).T) - radius) <= FIT_TOL * radius
    if keep.sum() >= 3:
        centre, radius = circle(rim[keep])
    best, _ = sector_max(uv, centre)
    r = float(np.median(best))
    return (centre, r, best) if r > 0 else None


def tilt(P, o, a, centre, r):
    """The wheel's own axle, from the tread: per sector, the mean s of the surface points P from RIM_FIT r to R_OUT r
    from the centre line; a tilted wheel's s goes up and down once around the axle, s = A + B cos t + C sin t, fitted
    twice (the second time without the sectors more than FIT_TOL r off the first fit, such as a bracket's). Returns the
    unit axle, or a itself when the tread is in fewer than half the sectors."""
    _, e1, e2 = basis(a)
    q = P - (o + centre[0] * e1 + centre[1] * e2)
    s = q @ a
    d = np.linalg.norm(q - np.outer(s, a), axis=1)
    k = sector(np.c_[q @ e1, q @ e2])
    tread = (d >= RIM_FIT * r) & (d <= R_OUT * r)
    t, mean = [], []
    for j in range(SECTORS):
        m = tread & (k == j)
        if m.any():
            t.append((j + 0.5) * 2 * math.pi / SECTORS - math.pi)
            mean.append(float(s[m].mean()))
    if len(t) < SECTORS / 2:
        return a
    t, mean = np.array(t), np.array(mean)
    A = np.c_[np.ones(len(t)), np.cos(t), np.sin(t)]
    coef, *_ = np.linalg.lstsq(A, mean, rcond=None)
    keep = np.abs(A @ coef - mean) <= FIT_TOL * r
    if keep.sum() >= SECTORS / 3:
        coef, *_ = np.linalg.lstsq(A[keep], mean[keep], rcond=None)
    own = a - (coef[1] / r) * e1 - (coef[2] / r) * e2
    return own / np.linalg.norm(own)


def measure(wheel, others, origin, axis):
    """The measures of one wheel (see the module docstring), or None when it cannot be measured.
    wheel: (vertices, triangles) in W; others: {link: (vertices, triangles)} of the links that do not move with it;
    origin, axis: its joint's, in W. Returns {r, width, s0, axis (the wheel's own axle), centre (a point of its centre
    line, in its middle plane), tilt_deg, off_centre, extra, elsewhere: {link: share}, short (the sectors' angles in
    degrees about e1), filled (the short sectors where another link holds surface on the round shape)}."""
    rng = np.random.default_rng(0)  # the same points for the same meshes, so the same report
    o = np.asarray(origin, float)
    joint = np.asarray(axis, float) / np.linalg.norm(axis)
    V = np.asarray(wheel[0], float)
    if len(V) < MIN_VERTICES:
        return None
    P = sample(*wheel, SAMPLES, rng)
    a = joint
    for _ in range(2):  # the joint's axis gives the first outline; the wheel's own axle, fitted to it, the second
        fit = outline(V, o, a)
        if fit is None:
            return None
        a = tilt(P, o, a, fit[0], fit[1])
    fit = outline(V, o, a)
    if fit is None:
        return None
    centre, r, best = fit
    a, e1, e2 = basis(a)
    line = o + centre[0] * e1 + centre[1] * e2  # a point of the wheel's centre line
    hs, hd = NEAR_S * r / 2, NEAR_D * r / 2  # a fine grid of half the window, so that 2 cells each way are the window

    def polar(points):
        q = points - line
        s = q @ a
        return s, np.linalg.norm(q - np.outer(s, a), axis=1), sector(np.c_[q @ e1, q @ e2])

    def code(s, d):  # the fine cell of each point, as one integer
        return (np.floor(s / hs).astype(np.int64) + 10 ** 7) * 10 ** 5 + np.floor(d / hd).astype(np.int64)

    s, d, k = polar(P)
    outer = (d >= INNER * r) & (d <= R_OUT * r)
    cells = code(s[outer], d[outer])
    # Each sector's points mark the fine cells within the window of them; a fine cell that the points of at least COVER
    # of the sectors mark is on the round shape.
    window = np.array([ds * 10 ** 5 + dd for ds in range(-2, 3) for dd in range(-2, 3)], np.int64)
    marks = [np.unique((cells[k[outer] == j][:, None] + window).ravel()) for j in range(SECTORS)]
    ids, counts = np.unique(np.concatenate(marks), return_counts=True)
    round_cells = ids[counts >= COVER * SECTORS]
    is_round = np.zeros(len(s), bool)
    is_round[outer] = np.isin(cells, round_cells)
    if not is_round.any():
        return None
    lo, hi = np.quantile(s[is_round], [0.02, 0.98])
    extra = ~((d < INNER * r) | is_round)
    elsewhere, filled = {}, set()
    short = [j for j in range(SECTORS) if best[j] < SHORT * r]
    wheel_area = float(faces(*wheel)[1].sum())
    for link, (Vo, Fo) in others.items():
        if not short:
            break
        Vo, Fo = np.asarray(Vo, float), np.asarray(Fo, int)
        so, do, _ = polar(Vo)
        near = (do <= 1.2 * R_OUT * r) & (so >= lo - 0.2 * (hi - lo)) & (so <= hi + 0.2 * (hi - lo))
        F = Fo[near[Fo].any(axis=1)]  # the faces with a corner near the wheel, sampled as densely as the wheel
        n = int(round(SAMPLES * float(faces(Vo, F)[1].sum()) / wheel_area)) if len(F) else 0
        so, do, ko = polar(sample(Vo, F, n, rng))
        inside = ((do >= RIM * r) & (do <= R_OUT * r) & (so > lo + EDGE * (hi - lo)) & (so < hi - EDGE * (hi - lo))
                  & np.isin(code(so, do), round_cells) & np.isin(ko, short))
        if inside.any():
            elsewhere[link] = float(inside.sum()) / SAMPLES
            filled |= set(ko[inside].tolist())
    angle = lambda j: round((j + 0.5) * 360 / SECTORS - 180)  # noqa: E731 - the sector's middle, about e1
    middle = line + 0.5 * (lo + hi) * a  # the wheel's centre, in its middle plane
    off = (middle - o) - ((middle - o) @ joint) * joint
    return {"r": r, "width": float(hi - lo), "s0": float(0.5 * (lo + hi)), "axis": a.tolist(), "centre": middle.tolist(),
            "tilt_deg": math.degrees(math.acos(min(1.0, abs(float(a @ joint))))), "off_centre": float(np.linalg.norm(off)),
            "extra": float(extra.mean()), "elsewhere": elsewhere,
            "short": [angle(j) for j in short], "filled": [angle(j) for j in short if j in filled]}


def upright(up):
    """The rotation that turns the up hint onto +z."""
    u = np.asarray(up, float) / np.linalg.norm(up)
    v, c = np.cross(u, [0.0, 0.0, 1.0]), float(u[2])
    if c < -1 + 1e-9:
        return np.diag([1.0, -1.0, -1.0])
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K / (1 + c)


def wheels(joints, meshes, up=None):
    """{link: (origin, axis)} of the wheels among the joints (see the module docstring). joints: full joints in W;
    meshes: {link: trimesh} of tools.link_meshes; up: the up hint in W ({} without one)."""
    from harpor.parts import joints as J
    from harpor.physics import mjcf

    if up is None or not meshes:
        return {}
    R = upright(up)
    floor = min(float((np.asarray(m.vertices, float) @ R.T)[:, 2].min()) for m in meshes.values() if len(m.vertices))
    turning = {k for k, j in joints.items() if J.full_turn(j)}
    out = {}
    for k in sorted(turning):
        j = joints[k]
        if any(joints[c].get("parent") == k for c in turning) or k not in meshes:
            continue
        upright_joint = {**j, "origin": (R @ np.asarray(j["origin"], float)).tolist(),
                         "axis": (R @ np.asarray(j["axis"], float)).tolist()}
        if mjcf.wheel_shape(np.asarray(meshes[k].vertices, float) @ R.T, upright_joint, floor) is not None:
            out[k] = (j["origin"], j["axis"])
    return out


def check(joints, carriers, meshes, up=None):
    """{link: measures, with findings [{code, link, measured, expected, why, counts?}]} of every wheel (see the module
    docstring). carriers: tools.carriers, so that the links that move with a wheel count as the wheel; the other
    arguments are wheels'."""
    out = {}
    for link, (origin, axis) in wheels(joints, meshes, up).items():
        group = {k for k, c in carriers.items() if c == carriers.get(link, link)} | {link}
        others = {k: (m.vertices, m.faces) for k, m in meshes.items() if k not in group}
        m = measure((meshes[link].vertices, meshes[link].faces), others, origin, axis)
        if m is None:
            continue
        out[link] = {**m, "findings": findings(link, m, joints[link].get("parent"))}
    return out


def findings(link, m, parent):
    """The findings of one wheel's measures (see the module docstring); parent: its joint's parent link."""
    r = m["r"]
    size = (f"radius r = {r:.4g} m and width {m['width']:.4g} m, about the centre line through {_xyz(m['centre'])} "
            f"along {_xyz(m['axis'])}")
    out = []
    if m["tilt_deg"] > TILT_DEG:
        out.append(_finding("wheel_axis_tilted", link, round(m["tilt_deg"], 2), TILT_DEG,
                            f"the joint's axis is {m['tilt_deg']:.1f} degrees from the wheel's own axle ({size}), so "
                            "the wheel wobbles as it turns: set the joint's axis to that axle, the normal of the "
                            "wheel's flat side"))
    if m["off_centre"] > OFF_CENTRE * r:
        out.append(_finding("wheel_off_centre", link, round(m["off_centre"], 5), round(OFF_CENTRE * r, 5),
                            f"the joint's axis is {m['off_centre']:.3g} m from the centre of the wheel's round outline "
                            f"({size}), so the wheel wobbles as it turns: put the joint's origin on that centre line"))
    if m["extra"] > EXTRA:
        out.append(_finding("wheel_extra_surface", link, round(m["extra"], 4), EXTRA,
                            f"{m['extra']:.0%} of the wheel's surface is not part of its round shape ({size}): faces "
                            f"further than {R_OUT:g} r from the axle, or from {INNER:g} r outward where the surface does "
                            "not go all the way around the axle, such as the plates of a bracket or a fork. They turn "
                            f"with the wheel. Move them to {parent or 'the part that holds the wheel'} with move_faces"))
    worst = max(m["elsewhere"].items(), key=lambda kv: kv[1], default=(None, 0.0))
    if worst[1] > ELSEWHERE:
        out.append(_finding("wheel_surface_elsewhere", link, round(worst[1], 4), ELSEWHERE,
                            f"{worst[0]} holds surface on the wheel's round shape ({size}), {RIM:g} r to {R_OUT:g} r "
                            f"from the axle, of {worst[1]:.0%} of the wheel's area: pieces of the wheel that do not "
                            f"turn with it, so the wheel has a gap. Move them from {worst[0]} to {link} with "
                            "move_faces"))
    gaps = [x for x in m["short"] if x not in m["filled"]]
    if gaps:
        out.append(_finding("wheel_gap", link, len(gaps), 0,
                            f"{len(gaps)} of the {SECTORS} sectors of the outline reach under {SHORT:g} r ({size}) and "
                            "no part holds the missing surface: the reconstruction did not capture it. Leave it, and "
                            "name it in a limitation", counts=False))
    return out


def _finding(code, link, measured, expected, why, counts=None):
    f = {"code": code, "link": link, "measured": measured, "expected": expected, "why": why}
    if counts is not None:
        f["counts"] = counts
    return f


def _xyz(p):
    return "(" + ", ".join(f"{x:.4g}" for x in p) + ")"
