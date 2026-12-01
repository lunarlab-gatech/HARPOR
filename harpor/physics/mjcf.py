"""Write a MuJoCo model (MJCF) for one aligned GLB and its VoMP rigid-body numbers (README.md note 7).

    python -m harpor.physics.mjcf --glb aligned.glb --summary summary.json --out DIR [--name chair]
        [--friction F] [--coacd-threshold 0.05] [--fixed-base]

Writes into DIR:
  <name>.xml   the object: one body with a free joint, the VoMP inertial (mass, COM and fullinertia
               from summary.json "rigid_body"), visual meshes that do not collide, and convex collision meshes
  scene.xml    a floor, a light and the object, for the viewer:
               python -m mujoco.viewer --mjcf DIR/scene.xml
  assets/      visual_<k>.obj, texture_<k>.png and collision_<j>.obj
  mjcf.json    inputs, versions, counts and the starting height

The GLB must be in frame S (harpor.physics.align): glTF y up and meters, with the bottom at z = 0.
MuJoCo's z-up body frame is S, (x, y, z)_S = (x, -z, y)_glTF, and summary.json uses the same frame.
MuJoCo reads only STL, OBJ and MSH meshes, only the first object of an OBJ and only PNG textures,
so each glTF primitive becomes its own OBJ with its UVs and its base-colour texture as a PNG. Its OBJ
decoder flips v (1 - v) on load, so the OBJ keeps the usual bottom-left UV origin, as trimesh stores it.
build(..., textures=False) writes no PNG and no UVs, for a model that is only simulated (harpor.physics.sim_check
and harpor.physics.supervise).
A mesh geom collides as its convex hull, so the whole object is split into convex parts with CoACD.
Every mesh asset uses inertia="shell" (MuJoCo 3.3 or newer), because MuJoCo computes each mesh's
volume even when the mesh carries no mass, and open meshes (surfaces that are not closed) fail that check.
All geoms have density 0: the body's mass and inertia come only from <inertial>.
VoMP does not predict friction or restitution. The friction is summary.json "friction", which the estimate
stage adds (harpor.webapp.estimate_step: the job's model gives one value for the object). --friction overrides it,
and a summary without one (VoMP's alone) needs --friction. The friction is the sliding friction of every
collision geom, of every link, and of the floor in scene.xml, and mjcf.json records the value used. MuJoCo
combines two geoms of equal priority by taking the larger friction, so in another scene the effective value is
max(this friction, the partner's). Restitution and contact softness stay at MuJoCo's defaults.

A GLB with joints (harpor.parts.joints, in frame S after harpor.physics.align; README.md note 10) gives
one body per link instead. The root link is the body <name> (a free joint unless the GLB has a fixed base
or --fixed-base is given); every other link is a body <name>_<link> nested under its parent at pos 0,
since all links share frame S, with a hinge or slide joint at the joint's origin and axis, limited to
[lower, upper], or no joint (fixed). A link without a joint is welded, with a warning, to the link of its
nearest glTF ancestor that holds a mesh, or else to the root (harpor.parts.joints.welds).
CoACD runs per link (assets/collision_<link>_<j>.obj). Each link's inertial is its own rigid body from VoMP's
materials (summary.json links, harpor.physics.material_transfer on the link GLBs); a link without one gets its
hulls filled at the object's median density, with a warning.
MuJoCo does not collide bodies welded together, nor a body with its parent unless that parent is welded to
the world (a fixed base). So <contact> excludes, whatever the base, every jointed link and the links welded
to it from its parent's links, and also two links that touch at rest (convex hulls within 1 mm), such as
two doors or two stacked drawers, with a warning.
mjcf.json adds links {name: {body, inertial, source, collision_hulls, ...}}, joints, root, fixed_base,
loose, welded {loose link: link}, excluded_pairs and warnings; its inertial is then the sum of the links.
Each hinge or slide has joint damping and a position actuator of the same name, with ctrl limited to the joint's
range. Their gains scale with I, the inertia of the links that move with the joint about its axis line (parallel
axis), or their mass for a slide: kp = w^2 I, kv = 2 w I and damping 0.2 kv, with w = 2 pi 5 rad/s, so that a
joint of any size tracks alike and stays stable. At ctrl 0 the actuator holds the joint at rest. mjcf.json adds
actuators {link: {name, kind, inertia, kp, kv, damping}}.
A hinge whose range spans a full turn (harpor.parts.joints.full_turn: a wheel, or a caster's swivel) turns freely
instead (free_spin, the default): no limit, damping I / FREE_TAU (a free spin slows with a time constant of 100 s) and a
motor actuator (torque, gear 1, ctrl within +-EFFORT N m, the URDF's effort), which applies no torque at ctrl 0.
Its actuators entry is {name, kind "motor", inertia, effort, damping}, and its joints entry has continuous true.
harpor.physics.sim_check builds with free_spin=False, so that a position actuator drives every hinge.
A link is a wheel (wheels, the default) when its joint is such a free hinge, its axle is within WHEEL_TILT degrees
of the horizontal, and the axle's height over the object's lowest point is WHEEL_RADIUS_SHARE of the link's own
radius about the axle (the 98th percentile of its vertices' distances). The reconstruction makes wheels lumpy, so
a wheel collides as one cylinder on its axle instead of hulls: the radius is that height, so that it touches the
floor at rest. A raised wheel, whose axle is higher than that, as on an object that stands tilted in S (a chair 4.6
degrees, so that four of its five wheels were 4 to 42 mm off the floor), is a wheel when it is round: seen along the
axle, each side of its outline is within WHEEL_ROUND of 2 r and the axle within WHEEL_ROUND r of the outline's middle,
with r its own radius. Its cylinder takes that radius, and the settling puts the object on its wheels. The cylinder
is in the wheel's mid-plane (the middle of the link's extent along the axle, 2nd to 98th percentile) and at most
WHEEL_TREAD_SHARE of its radius wide: both edges of a wide cylinder touch the floor, and that pair of contacts resists
a caster's swivel, so that a push turns the object by an amount that changes with the friction. Its visual stays.
The links entry of a wheel has collision_hulls 0 and wheel {center, axis, radius, half_width (the cylinder's),
mesh_radius, mesh_half_width (the link's), tilt_deg, raised}; a WHEEL_SIDES-sided prism of the cylinder stands for it
in the touch test, and a prism as wide as the link in a hull inertial. A GLB that is not in frame S (sim_check's)
builds with wheels=False.
"""

import argparse
import hashlib
import json
import os
import re
from pathlib import Path
from xml.sax.saxutils import quoteattr

import numpy as np

from harpor import frames
from harpor.parts import joints as joint_spec
from harpor.physics.mass import combine

OMEGA = 2 * np.pi * 5  # rad/s, the natural frequency of a joint on its position actuator
FREE_TAU = 100.0  # s: a free hinge's damping is I / FREE_TAU, so that a wheel rolls practically freely
EFFORT = 100.0  # N m: the torque range of a free hinge's motor, as the URDF's effort
WHEEL_TILT = 30.0  # degrees: a wheel's axle is at most this far from the horizontal
WHEEL_RADIUS_SHARE = (0.7, 1.15)  # a wheel's axle height over the lowest point, as a share of its own radius
WHEEL_SIDES = 30  # sides of the prism that stands for a wheel's cylinder (touch test, hull inertial)
WHEEL_TREAD_SHARE = 0.1  # a wheel's collision cylinder is at most this share of its radius wide
WHEEL_ROUND = 0.1  # a raised wheel's outline along its axle: sides within this share of 2 r, its axle of r


def z_to(axis):
    """(quaternion w x y z, rotation matrix) of the shortest turn that takes +z onto axis (a half turn about x for
    -z). MuJoCo's cylinder lies along its local z axis."""
    a = np.asarray(axis, float)
    a = a / np.linalg.norm(a)
    c = float(a[2])
    q = np.array([0.0, 1.0, 0.0, 0.0]) if 1 + c < 1e-9 else np.array([1 + c, -a[1], a[0], 0.0])  # (1 + z.a, z x a)
    q = q / np.linalg.norm(q)
    w, x, y, z = q
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                  [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                  [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
    return q.tolist(), R


def wheel_shape(vertices, joint, floor_z):
    """The collision cylinder of a wheel link (see the module docstring), or None for a link that is not a wheel.
    vertices: the link's, in S; joint: its joint, in S; floor_z: the object's lowest point."""
    if not joint_spec.full_turn(joint):
        return None
    a = np.asarray(joint["axis"], float)
    a = a / np.linalg.norm(a)
    if abs(a[2]) > np.sin(np.radians(WHEEL_TILT)):
        return None
    v = np.asarray(vertices, float) - np.asarray(joint["origin"], float)
    t = v @ a
    perp = v - np.outer(t, a)
    r_mesh = float(np.percentile(np.linalg.norm(perp, axis=1), 98))
    if r_mesh <= 0:
        return None
    lo, hi = np.percentile(t, [2, 98])
    center = np.asarray(joint["origin"], float) + a * (lo + hi) / 2
    half = max(float(hi - lo) / 2, 0.002)
    # The cylinder's lowest point is center_z - r cos(tilt) - h sin(tilt), with h its half width; r puts that point on
    # the floor. h is WHEEL_TREAD_SHARE r / 2, or the link's half extent when that is less.
    cos_t, sin_t, height = float(np.sqrt(1 - a[2] ** 2)), abs(float(a[2])), float(center[2]) - floor_z
    r = height / (cos_t + WHEEL_TREAD_SHARE * sin_t / 2)
    h = WHEEL_TREAD_SHARE * r / 2
    if half < h:
        h = half
        r = (height - h * sin_t) / cos_t
    raised = r > WHEEL_RADIUS_SHARE[1] * r_mesh
    if raised:
        # The axle is too high for the wheel to reach the lowest point, as on an object that stands tilted in S. A round
        # link is still a wheel: its cylinder takes its own radius, and the settling puts it on the floor.
        e1 = np.cross(a, [0.0, 0.0, 1.0])
        e1 /= np.linalg.norm(e1)
        p = perp @ np.stack([e1, np.cross(a, e1)]).T  # the link seen along its axle
        middle, sides = (p.max(0) + p.min(0)) / 2, p.max(0) - p.min(0)
        if (np.abs(sides - 2 * r_mesh).max() > WHEEL_ROUND * 2 * r_mesh
                or np.linalg.norm(middle) > WHEEL_ROUND * r_mesh):
            return None
        r, h = r_mesh, min(WHEEL_TREAD_SHARE * r_mesh / 2, half)
    elif r < WHEEL_RADIUS_SHARE[0] * r_mesh:
        return None
    return {"center": center.tolist(), "axis": a.tolist(), "radius": float(r), "half_width": h, "mesh_radius": r_mesh,
            "mesh_half_width": half, "tilt_deg": float(np.degrees(np.arcsin(min(1.0, sin_t)))), "raised": bool(raised)}


def wheel_hull(wheel, half_width=None):
    """(vertices, faces) of a WHEEL_SIDES-sided prism of a wheel's cylinder, in S, or of a cylinder on the same axle
    that is 2 half_width wide."""
    import trimesh

    c = trimesh.creation.cylinder(radius=wheel["radius"], height=2 * (half_width or wheel["half_width"]),
                                  sections=WHEEL_SIDES)
    _, R = z_to(wheel["axis"])
    return np.asarray(c.vertices) @ R.T + wheel["center"], np.asarray(c.faces)


def shared_visual(visual):
    """A copy of a primitive's visual that keeps its material, not a copy of it: a material's copy copies its images,
    which decodes each again, once for every primitive and every node that uses it (load_s)."""
    import trimesh

    if not isinstance(visual, trimesh.visual.TextureVisuals):
        return visual.copy()
    return trimesh.visual.TextureVisuals(uv=None if visual.uv is None else visual.uv.copy(), material=visual.material,
                                         face_materials=visual.face_materials)


def load_s(glb, by_link=False):
    """[(name, trimesh.Trimesh)] of every glTF primitive, with node transforms applied, in frame S.
    by_link=True gives [(link, name, mesh)]: link is the glTF mesh node that holds the primitive (trimesh
    gives each primitive of a node with several its own child frame)."""
    import trimesh

    T = np.eye(4)
    T[:3, :3] = frames.W_FROM_GLTF  # the stock glTF import: S is W's numbers
    scene = trimesh.load(glb, force="scene")
    if by_link:
        from harpor.physics.align import read_glb

        mesh_nodes = set(joint_spec.mesh_nodes(read_glb(glb)[0]))
        parents = scene.graph.transforms.parents
    out = []
    for node in scene.graph.nodes_geometry:
        M, g = scene.graph[node]
        src = scene.geometry[g]
        m = src.copy(include_cache=True, include_visual=False)  # keep the glTF normals; the transform rotates them
        m.visual = shared_visual(src.visual)
        m.apply_transform(T @ M)
        name = f"{node}" if node == g else f"{node}/{g}"
        if by_link:
            link = node
            while link not in mesh_nodes and link in parents:
                link = parents[link]
            out.append((link if link in mesh_nodes else node, name, m))
        else:
            out.append((name, m))
    return out


def write_obj(path, vertices, faces, uv=None, normals=None):
    """Minimal single-object OBJ (1-based indices; vt and vn share the vertex index)."""
    lines = [f"v {x:.7g} {y:.7g} {z:.7g}" for x, y, z in vertices]
    if uv is not None:
        lines += [f"vt {u:.7g} {v:.7g}" for u, v in uv]
    if normals is not None:
        lines += [f"vn {x:.6g} {y:.6g} {z:.6g}" for x, y, z in normals]
    f1 = np.asarray(faces) + 1
    if uv is not None and normals is not None:
        lines += [f"f {a}/{a}/{a} {b}/{b}/{b} {c}/{c}/{c}" for a, b, c in f1]
    elif uv is not None:
        lines += [f"f {a}/{a} {b}/{b} {c}/{c}" for a, b, c in f1]
    elif normals is not None:
        lines += [f"f {a}//{a} {b}//{b} {c}//{c}" for a, b, c in f1]
    else:
        lines += [f"f {a} {b} {c}" for a, b, c in f1]
    Path(path).write_text("\n".join(lines) + "\n")


def visual_parts(meshes, assets, textures=True):
    """Write the visual OBJs and PNGs (no PNG or UVs without textures). Returns ([{name, mesh, texture, rgba,
    faces}], [skipped]). A primitive with under 4 distinct vertices or no area cannot be a MuJoCo mesh and is
    skipped."""
    parts, skipped = [], []
    for k, (name, m) in enumerate(meshes):
        if len(np.unique(m.vertices, axis=0)) < 4 or m.area < 1e-12:
            skipped.append({"name": name, "vertices": len(m.vertices), "area_m2": float(m.area)})
            continue
        vis = getattr(m, "visual", None)
        mat = getattr(vis, "material", None)
        uv = getattr(vis, "uv", None)
        tex = getattr(mat, "baseColorTexture", None)
        factor = getattr(mat, "baseColorFactor", None)
        if factor is None and vis is not None and getattr(vis, "kind", None) == "vertex":
            factor = np.asarray(vis.vertex_colors).mean(0)
        rgba = np.ones(4) if factor is None else np.asarray(factor, float).reshape(-1)[:4]
        if rgba.max() > 1:
            rgba = rgba / 255
        has_tex = textures and tex is not None and uv is not None and len(uv) == len(m.vertices)
        write_obj(assets / f"visual_{k}.obj", m.vertices, m.faces, np.asarray(uv) if has_tex else None,
                  np.asarray(m.vertex_normals))
        if has_tex:
            tex.convert("RGB").save(assets / f"texture_{k}.png")
        parts.append({"name": name, "mesh": f"visual_{k}", "texture": f"texture_{k}" if has_tex else None,
                      "rgba": rgba.tolist(), "faces": len(m.faces)})
    return parts, skipped


HULL_CACHE = "HARPOR_HULL_CACHE"  # a folder of decompositions, set by the agent session's checks (convex_parts)


def convex_parts(vertices, faces, threshold=0.05, seed=0):
    """CoACD convex decomposition: [(vertices, faces)]. With HARPOR_HULL_CACHE set to a folder (an agent session's
    control/hulls, which the host check and the judge share), a mesh that was decomposed before with the same
    threshold and seed is read from it: they build the same links again in every round, and the judge builds them
    twice (its settling and its joint motions). A broken entry is computed again."""
    v, f = np.asarray(vertices, float), np.asarray(faces, np.int64)
    folder = os.environ.get(HULL_CACHE)
    path = None
    if folder:
        key = hashlib.sha256(v.tobytes() + f.tobytes() + f"{threshold!r}:{seed}".encode()).hexdigest()
        path = Path(folder) / f"{key}.npz"
        try:
            with np.load(path) as z:
                return [(z[f"v{i}"], z[f"f{i}"]) for i in range(int(z["n"]))]
        except (OSError, ValueError, KeyError):
            pass
    import coacd

    coacd.set_log_level("error")
    hulls = [(np.asarray(hv), np.asarray(hf)) for hv, hf in
             coacd.run_coacd(coacd.Mesh(v, f), threshold=threshold, seed=seed)]
    if path is not None:
        tmp = path.with_name(f"{path.stem}.{os.getpid()}.tmp.npz")
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(tmp, n=len(hulls), **{f"{k}{i}": a for i, h in enumerate(hulls) for k, a in zip("vf", h)})
            os.replace(tmp, path)
        except OSError:
            tmp.unlink(missing_ok=True)
    return hulls


def _head(name, friction, visuals):
    """The model's opening lines up to its visual assets: compiler, the visual and collision classes, and
    each visual's texture, material and mesh."""
    a = quoteattr
    lines = [f'<mujoco model={a(name)}>',
             '  <compiler angle="radian" meshdir="assets" texturedir="assets"/>',
             '  <default>',
             f'    <default class={a(name + "_visual")}>',
             '      <geom type="mesh" contype="0" conaffinity="0" group="2" density="0"/>',
             '    </default>',
             f'    <default class={a(name + "_collision")}>',
             f'      <geom type="mesh" group="3" density="0" friction="{friction:g} 0.005 0.0001" '
             'rgba="0.8 0.4 0.2 0.4"/>',
             '    </default>',
             '  </default>',
             '  <asset>']
    for v in visuals:
        if v["texture"]:
            lines.append(f'    <texture name={a(name + "_" + v["texture"])} type="2d" file="{v["texture"]}.png"/>')
        r = " ".join(f"{c:.4g}" for c in v["rgba"])
        tex = f' texture={a(name + "_" + v["texture"])}' if v["texture"] else ""
        lines.append(f'    <material name={a(name + "_" + v["mesh"])} rgba="{r}"{tex}/>')
        lines.append(f'    <mesh name={a(name + "_" + v["mesh"])} file={a(v["mesh"] + ".obj")} inertia="shell"/>')
    return lines


def _vec(x):
    return " ".join(f"{c:.6g}" for c in x)


def object_xml(name, inertial, visuals, n_collision, friction, z0):
    a = quoteattr
    lines = _head(name, friction, visuals)
    for j in range(n_collision):
        lines.append(f'    <mesh name={a(f"{name}_collision_{j}")} file="collision_{j}.obj" inertia="shell"/>')
    pos = " ".join(f"{c:.6g}" for c in inertial["com"])
    full = " ".join(f"{c:.6g}" for c in inertial["fullinertia"])
    lines += ['  </asset>',
              '  <worldbody>',
              f'    <body name={a(name)} pos="0 0 {z0:.4g}">',
              '      <freejoint/>',
              f'      <inertial pos="{pos}" mass="{inertial["mass"]:.6g}" fullinertia="{full}"/>']
    for v in visuals:
        lines.append(f'      <geom name={a(name + "_" + v["mesh"])} class={a(name + "_visual")} '
                     f'mesh={a(name + "_" + v["mesh"])} material={a(name + "_" + v["mesh"])}/>')
    for j in range(n_collision):
        lines.append(f'      <geom name={a(f"{name}_collision_{j}")} class={a(name + "_collision")} '
                     f'mesh={a(f"{name}_collision_{j}")}/>')
    lines += ['    </body>', '  </worldbody>', '</mujoco>']
    return "\n".join(lines) + "\n"


def articulated_xml(name, root, children, joints, welded, links, visuals, friction, z0, free, excluded=(),
                    actuators=None):
    """The object as a body tree (see the module docstring). links: {link: {body, inertial, collision_hulls}};
    visuals carry their link; welded: {loose link: link}; excluded: link pairs that do not collide; actuators:
    {link: gains, from actuator_gains} of the hinges and slides."""
    a = quoteattr
    actuators = actuators or {}
    lines = _head(name, friction, visuals)
    for link, rec in links.items():
        for j in range(rec["collision_hulls"]):
            lines.append(f'    <mesh name={a(f"{name}_collision_{link}_{j}")} file={a(f"collision_{link}_{j}.obj")} '
                         'inertia="shell"/>')
    lines += ['  </asset>', '  <worldbody>']

    def body(link, depth, joint):
        ind = "  " * (depth + 2)
        rec = links[link]
        pos = f"0 0 {z0:.4g}" if link == root else "0 0 0"
        out = [f'{ind}<body name={a(rec["body"])} pos="{pos}">']
        if link == root and free:
            out.append(f"{ind}  <freejoint/>")
        if joint is not None and joint["type"] not in joint_spec.STATIC:
            kind = "hinge" if joint["type"] == "revolute" else "slide"
            limit = ('limited="false"' if actuators[link].get("kind") == "motor" else
                     f'range="{joint["lower"]:.6g} {joint["upper"]:.6g}" limited="true"')
            out.append(f'{ind}  <joint name={a(rec["body"] + "_joint")} type="{kind}" pos="{_vec(joint["origin"])}" '
                       f'axis="{_vec(joint["axis"])}" {limit} damping="{actuators[link]["damping"]:.6g}"/>')
        i = rec["inertial"]
        out.append(f'{ind}  <inertial pos="{_vec(i["com"])}" mass="{i["mass"]:.6g}" fullinertia="{_vec(i["fullinertia"])}"/>')
        for v in visuals:
            if v["link"] == link:
                out.append(f'{ind}  <geom name={a(name + "_" + v["mesh"])} class={a(name + "_visual")} '
                           f'mesh={a(name + "_" + v["mesh"])} material={a(name + "_" + v["mesh"])}/>')
        for j in range(rec["collision_hulls"]):
            out.append(f'{ind}  <geom name={a(f"{name}_collision_{link}_{j}")} class={a(name + "_collision")} '
                       f'mesh={a(f"{name}_collision_{link}_{j}")}/>')
        w = rec.get("wheel")
        if w:
            out.append(f'{ind}  <geom name={a(f"{name}_wheel_{link}")} class={a(name + "_collision")} type="cylinder" '
                       f'size="{w["radius"]:.6g} {w["half_width"]:.6g}" pos="{_vec(w["center"])}" '
                       f'quat="{_vec(z_to(w["axis"])[0])}"/>')
        for c in children[link]:
            out += body(c, depth + 1, joint_spec.full(joints[c]))
        for c in [k for k, h in welded.items() if h == link]:
            out += body(c, depth + 1, None)
        return out + [f"{ind}</body>"]

    lines += body(root, 0, None) + ['  </worldbody>']
    if excluded:
        lines.append('  <contact>')
        lines += [f'    <exclude body1={a(links[p]["body"])} body2={a(links[q]["body"])}/>' for p, q in excluded]
        lines.append('  </contact>')
    if actuators:
        lines.append('  <actuator>')
        lines += [f'    <motor name={a(g["name"])} joint={a(g["name"])} gear="1" ctrllimited="true" '
                  f'ctrlrange="{-g["effort"]:.6g} {g["effort"]:.6g}"/>' if g.get("kind") == "motor" else
                  f'    <position name={a(g["name"])} joint={a(g["name"])} kp="{g["kp"]:.6g}" kv="{g["kv"]:.6g}" '
                  f'ctrllimited="true" ctrlrange="{joints[k]["lower"]:.6g} {joints[k]["upper"]:.6g}"/>'
                  for k, g in actuators.items()]
        lines.append('  </actuator>')
    lines.append('</mujoco>')
    return "\n".join(lines) + "\n"


def halfspaces(hulls):
    """[(lo, hi, normals, offsets)] of convex hulls [(vertices, faces)]: the box around each and its face
    planes, n . x <= d inside. A flat hull, which has no faces of its own, stands as its box."""
    import trimesh

    out = []
    for v, f in hulls:
        v = np.asarray(v, float)
        lo, hi = v.min(0), v.max(0)
        try:
            h = trimesh.Trimesh(v, f, process=False).convex_hull
            n, d = h.face_normals, (h.face_normals * h.triangles[:, 0]).sum(1)
        except Exception:  # noqa: BLE001 - qhull refuses flat point sets
            n, d = np.vstack([np.eye(3), -np.eye(3)]), np.r_[hi, -lo]
        out.append((lo, hi, n, d))
    return out


def touching(a, b, tol=1e-3):
    """True when a hull of one set (halfspaces) overlaps one of the other or lies within about tol of it:
    some point is within tol of the inside of every face plane of both (a linear program)."""
    from scipy.optimize import linprog

    for lo_a, hi_a, na, da in a:
        for lo_b, hi_b, nb, db in b:
            if (lo_a > hi_b + tol).any() or (lo_b > hi_a + tol).any():
                continue  # the boxes around them are apart
            r = linprog(np.zeros(3), A_ub=np.vstack([na, nb]), b_ub=np.r_[da, db] + tol, bounds=[(None, None)] * 3,
                        method="highs")
            if r.status == 0:
                return True
    return False


def excluded_pairs(links, joints, welded, root, hulls):
    """[(link, link, why)] that must not collide (see the module docstring). why is "joint" for a jointed
    link (or a link welded to it) and its parent's links, "touch" for two links that touch at rest.
    hulls: {link: [(vertices, faces)]}."""
    planes = {}
    parent = {**{c: j["parent"] for c, j in joints.items() if j["parent"] != joint_spec.WORLD}, **welded}
    moving = {c for c, j in joints.items() if j["type"] not in joint_spec.STATIC}

    def group(k):  # the link whose body carries k's motion (MuJoCo's weld body)
        while k != root and k not in moving:
            k = parent[k]
        return k

    out = []
    for i, p in enumerate(links):
        for q in links[i + 1:]:
            gp, gq = group(p), group(q)
            if gp == gq:
                continue  # one rigid body: MuJoCo never collides it with itself
            if (gp in moving and group(parent[gp]) == gq) or (gq in moving and group(parent[gq]) == gp):
                out.append((p, q, "joint"))
            else:
                for k in (p, q):
                    if k not in planes:
                        planes[k] = halfspaces(hulls[k])
                if touching(planes[p], planes[q]):
                    out.append((p, q, "touch"))
    return out


def hull_inertial(hulls, density):
    """Mass properties of convex hulls [(vertices, faces)] filled at density (kg/m^3), about their COM."""
    import trimesh

    bodies = []
    for v, f in hulls:
        h = trimesh.Trimesh(v, f, process=False).convex_hull
        if h.volume > 0:
            h.density = density
            bodies.append({"mass": h.mass, "volume": h.volume, "com": h.center_mass.tolist(),
                           "inertia": h.moment_inertia.tolist()})
    if not bodies:
        raise ValueError("the collision hulls have no volume")
    return combine(bodies)


def moving_with(link, children, welded):
    """link and every link that moves with it: its jointed children, the links welded to these, and so on."""
    out, todo = [], [link]
    while todo:
        k = todo.pop()
        out.append(k)
        todo += children[k] + [w for w, h in welded.items() if h == k]
    return out


def axis_inertia(joint, inertials):
    """The inertia of rigid bodies [{mass, com, fullinertia}] about a hinge's axis line (parallel axis), or their
    mass for a slide."""
    whole = combine(inertials)
    if joint["type"] == "prismatic":
        return whole["mass"]
    a = np.asarray(joint["axis"], float)
    r = np.asarray(whole["com"]) - joint["origin"]
    r -= (r @ a) * a
    return float(a @ np.asarray(whole["inertia"]) @ a + whole["mass"] * r @ r)


def actuator_gains(joints, children, welded, links, free_spin=True):
    """{link: {name, kind, inertia, kp, kv, damping}} of every hinge and slide, or {name, kind "motor", inertia,
    effort, damping} of a full-turn hinge with free_spin (see the module docstring). links: {link: {body,
    inertial}}."""
    out = {}
    for link, rec in links.items():
        j = joints.get(link)
        if j is None or j["type"] in joint_spec.STATIC:
            continue
        I = axis_inertia(j, [links[k]["inertial"] for k in moving_with(link, children, welded)])
        if free_spin and joint_spec.full_turn(j):
            out[link] = {"name": rec["body"] + "_joint", "kind": "motor", "inertia": I, "effort": EFFORT,
                         "damping": I / FREE_TAU}
            continue
        kv = 2 * OMEGA * I
        out[link] = {"name": rec["body"] + "_joint", "kind": "position", "inertia": I, "kp": OMEGA ** 2 * I, "kv": kv,
                     "damping": 0.2 * kv}
    return out


def scene_xml(name, friction):
    return f"""<mujoco model={quoteattr(name + " scene")}>
  <include file="{name}.xml"/>
  <visual>
    <headlight diffuse="0.6 0.6 0.6" ambient="0.3 0.3 0.3" specular="0 0 0"/>
    <global azimuth="135" elevation="-25"/>
  </visual>
  <asset>
    <texture name="grid" type="2d" builtin="checker" rgb1="0.2 0.3 0.4" rgb2="0.1 0.2 0.3" width="512" height="512" mark="edge" markrgb="0.8 0.8 0.8"/>
    <material name="grid" texture="grid" texrepeat="4 4" reflectance="0.1"/>
  </asset>
  <worldbody>
    <light pos="0 0 3" dir="0 0 -1" directional="true"/>
    <geom name="floor" type="plane" size="0 0 0.05" friction="{friction:g} 0.005 0.0001" material="grid"/>
  </worldbody>
</mujoco>
"""


def build(glb, summary, out, name, friction=None, threshold=0.05, decompose=convex_parts, fixed_base=False,
          textures=True, free_spin=True, wheels=True):
    """Write the model (see the module docstring) and mjcf.json. friction None takes the summary's "friction";
    ValueError when it has none. fixed_base, free_spin and wheels apply to a GLB with joints."""
    import trimesh

    s = json.loads(Path(summary).read_text())
    if friction is None:
        if s.get("friction") is None:
            raise ValueError(f"{summary} has no friction: the estimate stage adds it, or give one")
        friction = float(s["friction"])
    joints, links = joint_spec.load(glb)
    if joints:
        return build_links(glb, summary, out, name, joints, links, friction, threshold, decompose, fixed_base,
                           textures, free_spin, wheels)
    out = Path(out)
    assets = out / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    rb = s["rigid_body"]
    meshes = load_s(glb)
    visuals, skipped = visual_parts(meshes, assets, textures)
    V = np.concatenate([m.vertices for _, m in meshes])
    F = np.concatenate([m.faces + o for (_, m), o in zip(meshes, np.cumsum([0] + [len(m.vertices) for _, m in meshes]))])
    # Weld the UV-seam copies so that CoACD sees one connected surface. It still remeshes (and
    # slightly inflates) a surface that is not watertight.
    welded = trimesh.Trimesh(V, F, process=False)
    welded.merge_vertices()
    hulls = decompose(np.asarray(welded.vertices), np.asarray(welded.faces), threshold)
    for j, (v, f) in enumerate(hulls):
        write_obj(assets / f"collision_{j}.obj", v, f)
    low = min(float(np.min(v[:, 2])) for v, _ in hulls)
    z0 = max(0.0, -low) + 0.005  # start just above the floor, so the hulls do not begin inside it
    (out / f"{name}.xml").write_text(object_xml(name, rb, visuals, len(hulls), friction, z0))
    (out / "scene.xml").write_text(scene_xml(name, friction))
    report = {"glb": str(Path(glb).resolve()), "summary": str(Path(summary).resolve()), "config": s.get("config"),
              "name": name, "friction": friction, "coacd_threshold": threshold, "visuals": visuals,
              "skipped_visuals": skipped, "collision_input_watertight": bool(welded.is_watertight),
              "collision_hulls": len(hulls), "collision_faces": int(sum(len(f) for _, f in hulls)),
              "lowest_collision_z": low, "start_z": z0, "inertial": {k: rb[k] for k in ("mass", "com", "fullinertia")}}
    (out / "mjcf.json").write_text(json.dumps(report, indent=1))
    return report


def build_links(glb, summary, out, name, joints, links, friction, threshold=0.05, decompose=convex_parts,
                fixed_base=False, textures=True, free_spin=True, wheels=True):
    """build() for a GLB with joints: one body per link (see the module docstring)."""
    import trimesh

    from harpor.physics.align import read_glb

    problems = joint_spec.validate(joints, links)
    if not problems and any(j["frame"] != "S" for j in joints.values()):
        problems.append("the joints must be in frame S; run harpor.physics.align first")
    if problems:
        raise ValueError(f"{glb}: bad joints: " + "; ".join(problems))
    out = Path(out)
    assets = out / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    s = json.loads(Path(summary).read_text())
    root, children, base = joint_spec.tree(joints, links)
    weld_to = joint_spec.welds(joints, links, root, joint_spec.holders(read_glb(glb)[0]))
    free = not (fixed_base or base)
    loaded = load_s(glb, by_link=True)
    visuals, skipped = visual_parts([(n, m) for _, n, m in loaded], assets, textures)
    link_of = {n: k for k, n, _ in loaded}
    for v in visuals:
        v["link"] = link_of[v["name"]]
    warnings = [f"{k} has no joint, so it is welded to {h}" for k, h in weld_to.items()]
    rho = s["median"]["density_kg_m3"]
    floor_z = min(float(m.vertices[:, 2].min()) for _, _, m in loaded if len(m.vertices))
    recs, hulls_of, wheel_of = {}, {}, {}
    for link in links:
        group = [m for k, _, m in loaded if k == link]
        if not group:
            raise ValueError(f"{glb}: the link {link} has no geometry")
        V = np.concatenate([m.vertices for m in group])
        F = np.concatenate([m.faces + o for m, o in zip(group, np.cumsum([0] + [len(m.vertices) for m in group]))])
        welded = trimesh.Trimesh(V, F, process=False)  # weld the UV-seam copies, as build() does
        welded.merge_vertices()
        wheel = None
        if wheels and free_spin and link in joints:
            wheel = wheel_shape(welded.vertices, joint_spec.full(joints[link]), floor_z)
        if wheel:
            hulls = [wheel_hull(wheel)]  # stands for the cylinder in the touch test; not written
            wheel_of[link] = wheel
        else:
            hulls = decompose(np.asarray(welded.vertices), np.asarray(welded.faces), threshold)
            for j, (v, f) in enumerate(hulls):
                write_obj(assets / f"collision_{link}_{j}.obj", v, f)
        vomp = s.get("links", {}).get(link)
        if vomp:
            inertial, source = vomp["rigid_body"], "vomp"
        else:  # a wheel's inertial is a cylinder as wide as the link, not its narrow collision cylinder
            body = [wheel_hull(wheel, wheel["mesh_half_width"])] if wheel else hulls
            inertial, source = hull_inertial(body, rho), "hull"
            warnings.append(f"{link} has no VoMP result, so its inertial is its collision hulls filled at the "
                            f"object's median density, {rho:g} kg/m^3")
        recs[link] = {"body": name if link == root else f"{name}_{link}", "source": source,
                      "inertial": {k: inertial[k] for k in ("mass", "com", "fullinertia")},
                      "collision_hulls": 0 if wheel else len(hulls),
                      "collision_input_watertight": bool(welded.is_watertight),
                      "visuals": [v["mesh"] for v in visuals if v["link"] == link]}
        if wheel:
            recs[link]["wheel"] = wheel
        hulls_of[link] = hulls
    all_hulls = [h for link in links if link not in wheel_of for h in hulls_of[link]]
    low = min([float(np.min(v[:, 2])) for v, _ in all_hulls] + ([floor_z] if wheel_of else []))
    z0 = max(0.0, -low) + 0.005  # as build()
    excluded = excluded_pairs(links, joints, weld_to, root, hulls_of)
    warnings += [f"{p} and {q} touch at rest, so they do not collide with each other" for p, q, why in excluded
                 if why == "touch"]
    actuators = actuator_gains(joints, children, weld_to, recs, free_spin)
    (out / f"{name}.xml").write_text(articulated_xml(name, root, children, joints, weld_to, recs, visuals, friction, z0,
                                                     free, [(p, q) for p, q, _ in excluded], actuators))
    (out / "scene.xml").write_text(scene_xml(name, friction))
    whole = combine([r["inertial"] for r in recs.values()])
    spec = [(c, joint_spec.full(joints[c])) for c in links if c in joints and joints[c]["parent"] != joint_spec.WORLD]
    report = {"glb": str(Path(glb).resolve()), "summary": str(Path(summary).resolve()), "config": s.get("config"),
              "name": name, "friction": friction, "coacd_threshold": threshold, "visuals": visuals,
              "skipped_visuals": skipped,
              "collision_input_watertight": all(r["collision_input_watertight"] for r in recs.values()),
              "collision_hulls": len(all_hulls), "collision_faces": int(sum(len(f) for _, f in all_hulls)),
              "lowest_collision_z": low, "start_z": z0, "inertial": {k: whole[k] for k in ("mass", "com", "fullinertia")},
              "root": root, "fixed_base": not free, "links": recs,
              "joints": [{"child": c, "parent": j["parent"], "type": j["type"], "pos": j["origin"], "axis": j["axis"],
                          "range": [j["lower"], j["upper"]],
                          "continuous": (actuators.get(c) or {}).get("kind") == "motor"} for c, j in spec],
              "wheels": list(wheel_of),
              "loose": list(weld_to), "welded": weld_to, "excluded_pairs": [[p, q] for p, q, _ in excluded],
              "actuators": actuators, "warnings": warnings}
    (out / "mjcf.json").write_text(json.dumps(report, indent=1))
    return report


def _body_points(m, d, body):
    """World vertices of the mesh geoms of one body, (N, 3)."""
    import mujoco

    pts = []
    for g in range(m.ngeom):
        if m.geom_bodyid[g] == body and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            mid = m.geom_dataid[g]
            v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
            pts.append(d.geom_xpos[g] + v @ d.geom_xmat[g].reshape(3, 3).T)
    return np.concatenate(pts)


def probe(m):
    """Forward kinematics with one hinge or slide joint at a time at its upper limit: the child body's
    mesh bounds at rest and there, and its largest vertex move."""
    import mujoco

    d = mujoco.MjData(m)
    out = []
    for i in range(m.njnt):
        if int(m.jnt_type[i]) not in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE)):
            continue
        b = m.jnt_bodyid[i]
        d.qpos[:] = m.qpos0
        mujoco.mj_kinematics(m, d)
        rest = _body_points(m, d, b)
        q = float(m.jnt_range[i][1]) if m.jnt_limited[i] else np.pi / 2  # a free hinge: a quarter turn
        d.qpos[m.jnt_qposadr[i]] = q
        mujoco.mj_kinematics(m, d)
        moved = _body_points(m, d, b)
        out.append({"joint": m.joint(i).name, "body": m.body(b).name, "q": q,
                    "max_move_m": float(np.linalg.norm(moved - rest, axis=1).max()),
                    "rest": [rest.min(0).tolist(), rest.max(0).tolist()],
                    "upper": [moved.min(0).tolist(), moved.max(0).tolist()]})
    return out


def rest_contacts(m):
    """Sorted [body, body] pairs of the object's own bodies (not the world) in contact at qpos0."""
    import mujoco

    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    pairs = {tuple(sorted((m.body(m.geom_bodyid[c.geom1]).name, m.body(m.geom_bodyid[c.geom2]).name)))
             for c in d.contact[:d.ncon] if m.geom_bodyid[c.geom1] and m.geom_bodyid[c.geom2]}
    return [list(p) for p in sorted(pairs)]


def check(out, name):
    """Compile scene.xml: the root body's mass and inertia (to compare with the inertial it was given), every
    body's mass, the hinge and slide joints, probe() of each, and the bodies in contact at rest."""
    import mujoco

    m = mujoco.MjModel.from_xml_path(str(Path(out) / "scene.xml"))
    b = m.body(name).id
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, m.body_iquat[b])
    R = R.reshape(3, 3)
    I = R @ np.diag(m.body_inertia[b]) @ R.T
    kinds = {int(mujoco.mjtJoint.mjJNT_HINGE): "hinge", int(mujoco.mjtJoint.mjJNT_SLIDE): "slide"}
    joints = [{"name": m.joint(i).name, "type": kinds[int(m.jnt_type[i])], "body": m.body(m.jnt_bodyid[i]).name,
               "range": m.jnt_range[i].tolist(), "limited": bool(m.jnt_limited[i])}
              for i in range(m.njnt) if int(m.jnt_type[i]) in kinds]
    return {"mujoco": mujoco.__version__, "nbody": m.nbody, "ngeom": m.ngeom, "nmesh": m.nmesh,
            "ntex": m.ntex, "mass": float(m.body_mass[b]), "com": m.body_ipos[b].tolist(),
            "fullinertia": [I[0, 0], I[1, 1], I[2, 2], I[0, 1], I[0, 2], I[1, 2]], "njnt": int(m.njnt),
            "bodies": {m.body(i).name: float(m.body_mass[i]) for i in range(1, m.nbody)},
            "joints": joints, "probe": probe(m) if joints else [], "rest_contacts": rest_contacts(m)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--glb", required=True)
    ap.add_argument("--summary", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", default="object")
    ap.add_argument("--friction", type=float, help='sliding friction (default: the summary\'s "friction")')
    ap.add_argument("--coacd-threshold", type=float, default=0.05)
    ap.add_argument("--fixed-base", action="store_true", help="a GLB with joints: no free joint on the root link")
    a = ap.parse_args()
    if not re.fullmatch(r"[A-Za-z_][\w-]*", a.name) or a.name == "scene":
        ap.error("--name must be a plain identifier other than 'scene' (scene.xml includes <name>.xml)")
    report = build(a.glb, a.summary, a.out, a.name, a.friction, a.coacd_threshold, fixed_base=a.fixed_base)
    report["compiled"] = check(a.out, a.name)
    (Path(a.out) / "mjcf.json").write_text(json.dumps(report, indent=1))
    print(json.dumps({k: report[k] for k in ("collision_hulls", "start_z", "inertial", "compiled")}, indent=1))


if __name__ == "__main__":
    main()
