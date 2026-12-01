"""The host's check of a candidate in a session with rounds (README.md notes 5 and 10; paper A.3, A.5 and A.6).

check(glb, control, original, timeout) runs on the host in envs/sam3d after a build or repair round
(harpor.agent.controller), and in an articulation also during a round, through the simulate helper
(harpor.agent.tools), while the agent is alive. It reads the GLB once without following a symlink, hashes it and
copies it to control/validate/<sha16>/candidate.glb, and every later step reads only that copy. The session's mode
(control/manifest.json) decides the steps.

A refinement compares the copy with original, root/original.glb (harpor.agent.surface.compare); a failure of the
comparison is surface_error.

An articulation (the parts of an articulated object, README.md note 10) runs:
1. Joints and links (harpor.parts.joints): J.validate's problems, and joints in a frame other than W, are
   invalid_joints, and nothing below runs on them. The link names must be file names (harpor.physics.align.
   safe_links), since harpor.physics.mjcf makes files and XML of them: else bad_link_name, and MuJoCo does not run.
2. The surface against original, as in a refinement.
3. Clearance in W on the link meshes (tools.link_meshes, tools.penetration), one hinge or slide at a time with every
   other joint at 0. The link meshes are the check's own copies, in which each small hole has a lid (tools.close_holes,
   up to tools.MAX_HOLE of the link's diagonal). The reference [l0, h0] is the joint's own limits, so a repair can narrow a range that collides
   as well as widen it or turn it around. control/ranges.json keeps, per "<link>|<type>", the widest interval that
   the joint had at a round's end (pin), and it sets only the floor below: a range cannot be shrunk to nothing to
   pass a test. Only check(..., pin_ranges=True), the check at a round's end, writes entries, so a draft that
   simulate checks does not set one, and a new type gets its own. At rest the moving links (the joint's child and
   the links it carries) must not lie in another link (rest_collision), and every other link must be closed, or
   inside and outside say nothing (clearance_missing); either ends the search (paper A.5). A link that the moving
   links are joined to (neighbors: the joint's parent, a link jointed to them, and the links fixed to either) may
   overlap them at rest when at most MAX_REST_SHARE of their samples lie deeper than its tolerance inside it, as a
   wheel overlaps the fork that the reconstruction fused it with; MuJoCo ignores such contact too. In the sweep
   such a link blocks a state only when a sample lies deeper inside it than at rest by more than its tolerance, or
   more than MAX_REST_SHARE of the samples lie inside it, so a door that swings into its frame is still blocked. Then for n = 0, 1, 2 the
   interval [l0, h0] (2/3)^n is swept at STEPS states each way from rest to its ends (none toward an end at 0) until
   one passes; a state fails when a sample lies deeper than the tolerance inside another link. A reduced interval is
   tried only while its span keeps the floor: MIN_SHARE of the widest span (of the limits now and of the entry of
   control/ranges.json), and MIN_HINGE for a hinge or the tolerance for a slide. None passing is axis_blocked, one
   passing after a reduction range_blocked (the declared range collides: narrow it to what is clear), and an achieved
   span under the floor range_short. The search stops with sim_timeout when the check's time is up.
   Before the clearance search, the wheel check (harpor.agent.wheels) measures every wheel, a link on a full-turn
   hinge, on the same link meshes: its findings (wheel_axis_tilted, wheel_off_centre, wheel_extra_surface and
   wheel_surface_elsewhere count; wheel_gap is report only) are the wheel's, and a fault of the check is the report's
   wheels {error}, which stops nothing (wheel_check).
4. MuJoCo: model.glb is the copy with its joints marked S but W's numbers (J.transform with the identity), which
   harpor.physics.sim_check builds with a fixed base, zero gravity and no floor, so up does not matter. It runs as
   HARPOR_MUJOCO (split like a shell) -m harpor.physics.sim_check through tools._run, from the repository with
   PYTHONSAFEPATH=1, so the helper's SIGTERM kills it too, within what the other steps left of timeout. Each hinge
   and slide runs over its achieved interval, which lies within its limits (without one it does not run); its
   findings count as sim_check gives them. Its error is compile_error; HARPOR_MUJOCO unset, not starting, exiting
   without a report or without its modules is sim_unavailable, and running out of time sim_timeout. A GLB without a
   hinge or slide is not simulated.
5. assess(requirements, report), with the requirements of control/parts.json.

A session with LiDAR geometry evidence (harpor.agent.lidar_geometry), in either mode, adds lidar: the host's score of
the candidate on the reserved returns, with all links at rest in an articulation. In sculpt mode its lidar_target (a
host-verifiable region still disagrees with the returns), lidar_regression (a region, a protected surface, a band or
a silhouette got worse) and lidar_error (the scorer failed on a candidate that it could check) count; lidar_coverage
and lidar_alignment, and every LiDAR finding in inspect mode, are informational (their counts field is false).

The report is cached at control/validate/<sha16>/report.json, bound to its key: VERSION, the GLB's sha256 and, with
LiDAR evidence, the original's, the evidence key and the mode; an articulation's cached report must also rest on the
widest spans of control/ranges.json now. So the check at a round's end reuses a simulate of the same bytes, unless a
reference changed since. A report with a failed step (errors, or the surface's, the LiDAR scorer's or MuJoCo's error)
is never cached.

assess gives each requirement a record {requirement, target, kind, joint, text, required, action, initial_state,
measured, findings, outcome}. A finding is {code, requirement, link, measured, expected, why} (and counts for a LiDAR
finding): a link's finding is the requirement's of that link, and a requirement adds link_missing, joint_missing,
joint_type_mismatch (joint unknown takes either moving joint), parent_mismatch (the joint's parent does not move with
the requirement's parent, or with any of its parents when its parent part has several links, report carriers),
range_short (an achieved span under MIN_SHARE of its test min_span; a span between that floor and the target meets
the requirement as reduced, see reduced: the target is the part list's estimate) and surface_assignment (its link
keeps under KEPT of its own native area). These stay in the record of a requirement that is not required, so an agent
that joins a fragment to its part is not asked for it. A part that the split did not find has a reserve (link_of):
the name of the link that an agent may create for it with add_part. While no mesh node has that name the requirement
adds part_missing, a local finding, so the next round is a repair; with the node it is assessed as a found part's is
(a new link has no native area, so it gets no surface_assignment). A not_found record without a reserve, or a part
not required that is gone, is unassessed. The outcomes (paper A.3): fail with a finding not in INCONCLUSIVE; else
inconclusive with a finding, or without a trajectory of at least MIN_STATES states of this candidate's sha256 for the
link (A.6); else pass.

Surface findings are reported and decide nothing (counts). scope (SCOPE, paper A.3) is structural with a structural
finding, else local with a local one, else none, and sim_unavailable makes it none, since no repair can be checked.
A refinement's outcome is pass when no finding counts. An articulation's is pass when every required requirement with
a link passes, no counting finding is structural and no counting LiDAR finding is open; the agent's verdict is not
part of it.

round_report(control, report, pick, errors) is the report of a round of the session: it adds what the round's pick
says, no_candidate or not_finished, so the round's outcome is pass only when the agent's verdict is complete or
unchanged (a refinement) or articulated (an articulation) too. feedback(report) is the report as text for the
agent's next prompt.
"""

import hashlib
import json
import math
import os
import shlex
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np

from harpor.agent import lidar_geometry, surface, tools, wheels
from harpor.fileio import read_json, write_json
from harpor.parts import joints as J

VERSION = 8  # of the report; 3 added lidar and the full cache key, 4 the see-through rule, 5 the surface split, 6 joints,
# 7 the lids on small holes (tools.close_holes), 8 the wheel check (harpor.agent.wheels)
REPO = Path(__file__).resolve().parents[2]
HOST_CHECK_TIMEOUT_S = 600.0  # the check at a round's end; simulate's is shorter (tools.SIMULATE_TIMEOUT_S)
SHRINK, REDUCTIONS = 2 / 3, 2  # paper A.5: [l0, h0] (2/3)^n, n up to 2
STEPS = 4  # sweep states each way from rest
MIN_SHARE, MIN_HINGE = 0.2, math.radians(10.0)  # the retained span: of h0 - l0, and at least this for a hinge
# The share of the moving links' samples that may lie deeper than the tolerance inside a link that they are joined
# to, at rest (validate.neighbors): a wheel in its fork, where the reconstruction fused them. The owner chose this
# on 2026-11-26 after the dumpster's casters; MuJoCo ignores contact between a body and its parent.
MAX_REST_SHARE = 0.05
SPAN_TOL = math.radians(5.0)  # an achieved span meets a min_span within this, so +-3.14 rad meets 6.283
KEPT = 0.5  # of a requirement link's own native area
MIN_STATES = 3  # of a trajectory (paper A.6)
MISSING = ("ModuleNotFoundError", "ImportError")  # sim_check errors of an env without its modules
MAX_FEEDBACK, MAX_TEXT = 6000, 300  # characters of feedback, and of one text in it before quoting
LOCAL, STRUCTURAL, NONE, REPORT_ONLY = "local", "structural", "none", "report only"
SCOPE = {  # paper A.3: local repairs, structural replanning, or nothing an agent can do; any other code is local
    "no_candidate": LOCAL, "not_finished": LOCAL, "bad_link_name": LOCAL, "joint_missing": LOCAL,
    "range_blocked": LOCAL, "range_short": LOCAL, "clearance_missing": LOCAL, "tracking": LOCAL, "unstable": LOCAL,
    "compile_error": LOCAL, "sim_timeout": LOCAL, "binding_mismatch": LOCAL, "validation_error": LOCAL,
    "surface_assignment": LOCAL, "part_missing": LOCAL, "physics_implausible": LOCAL,
    "wheel_axis_tilted": LOCAL, "wheel_off_centre": LOCAL, "wheel_extra_surface": LOCAL,
    "wheel_surface_elsewhere": LOCAL, "wheel_gap": LOCAL,
    "link_missing": STRUCTURAL, "joint_type_mismatch": STRUCTURAL, "parent_mismatch": STRUCTURAL,
    "invalid_joints": STRUCTURAL, "rest_collision": STRUCTURAL, "axis_blocked": STRUCTURAL,
    "sim_unavailable": NONE, "physics_unassessed": NONE}
# the test could not be done: the requirement is inconclusive, not failed
INCONCLUSIVE = ("compile_error", "sim_timeout", "sim_unavailable", "clearance_missing", "validation_error",
                "physics_unassessed")
LABELS = (STRUCTURAL, LOCAL, NONE, REPORT_ONLY)  # the order of findings in feedback
FINISHED = {"refinement": ("complete", "unchanged"), "articulation": ("articulated",)}  # verdicts of a round that ends


class OutOfTime(Exception):
    """The check's time ran out in a host step, which ends the check with sim_timeout (run)."""


def finding(code, link=None, measured=None, expected=None, why="", requirement=None, counts=None):
    f = {"code": code, "requirement": requirement, "link": link, "measured": measured, "expected": expected, "why": why}
    if counts is not None:
        f["counts"] = bool(counts)
    return f


def mode_of(control):
    """The session's mode: "articulation" or "refinement" (control/manifest.json; a refinement without one)."""
    return (read_json(Path(control) / "manifest.json") or {}).get("mode", "refinement")


def requirements(control):
    """The requirements of control/parts.json, the host's copy of the parts stage's record ([] without them)."""
    doc = read_json(Path(control) / "parts.json")
    reqs = doc.get("requirements") if isinstance(doc, dict) else None
    return [r for r in reqs if isinstance(r, dict)] if isinstance(reqs, list) else []


def read_ranges(control):
    """control/ranges.json, {"<link>|<type>": [l0, h0]} of the references; {} without it."""
    ranges = read_json(Path(control) / "ranges.json")
    return ranges if isinstance(ranges, dict) else {}


def directions(lo, hi, steps=STEPS):
    """The joint values of a sweep from rest: steps each way to hi and to lo, none toward an end at 0."""
    return [end * k / steps for end in (hi, lo) if end for k in range(1, steps + 1)]


def blocked(rep, child, qs, allow=None):
    """The first state of a penetration report with samples inside another link, as {q, inside_share, max_depth,
    worst_other_link}; None when all are clear. qs: the joint values of its states. allow: {link: depth} of the
    links that the moving links are joined to (neighbors): such a link blocks a state only when a sample lies deeper
    inside it than its allowed depth, or more than MAX_REST_SHARE of the samples lie deeper than its tolerance; then
    the state's numbers are that link's. Every other link blocks on one sample deeper than its tolerance."""
    for q, s in zip(qs, rep["joints"][child]["states"]):
        if allow is None:
            if s["max_depth"] > 0:
                return {"q": q, **{k: s[k] for k in ("inside_share", "max_depth", "worst_other_link")}}
            continue
        n = rep["joints"][child]["samples"]
        for k, v in sorted((s.get("by_link") or {}).items(), key=lambda kv: -kv[1]["deep"]):
            if (v["depth"] > allow[k] or v["deep"] > MAX_REST_SHARE * n) if k in allow else v["deep"]:
                return {"q": q, "inside_share": round(v["deep"] / n, 4), "max_depth": v["depth"], "worst_other_link": k}
    return None


def neighbors(joints, carrier, group, child):
    """The links that the moving links (group) of child's joint are joined to: the joint's parent with every link
    fixed to it (the same carrier), and each link whose moving joint hangs on a link of the group, with the links
    fixed to that one. MuJoCo ignores contact between a body and its parent."""
    bodies = {carrier.get(joints[child]["parent"])}
    bodies |= {carrier.get(k) for k, j in joints.items()
               if k not in group and j.get("parent") in group and j["type"] not in J.STATIC}
    return {k for k, c in carrier.items() if c in bodies and k not in group}


def in_time(deadline):
    """Raises OutOfTime when the check's time is up."""
    if time.time() >= deadline:
        raise OutOfTime("the clearance search ran past the check's time")


def clearance(meshes, joints, links, held, child, reference, deadline=math.inf, widest=0.0):
    """The clearance search of the hinge or slide of child from reference [l0, h0] (see the module docstring):
    {type, limits, reference, widest, floor, tolerance, rest, open, neighbors, rest_overlap ({neighbor: depth} of the
    overlaps allowed at rest), tests [{n, interval, blocked}], achieved, reductions}. meshes: tools.link_meshes; joints: full; held: holders; widest: the widest span that the joint had
    at a round's end (span), which with the reference's sets the floor. Raises OutOfTime when a sweep would start
    after deadline."""
    j = joints[child]
    carrier = tools.carriers(joints, links, held)
    l0, h0 = reference
    in_time(deadline)
    rest = tools.penetration(meshes, {child: j}, tools.sweep_poses(joints, links, held, child, [0.0]), carrier)
    group = rest["joints"][child]["moving_links"]
    near = neighbors(joints, carrier, group, child)
    samples = rest["joints"][child]["samples"]
    at_rest = {k: v for k, v in rest["joints"][child]["states"][0].get("by_link", {}).items() if k in near}
    fused = {k: v for k, v in at_rest.items() if v["deep"] <= MAX_REST_SHARE * samples}  # touching, as reconstructed
    allow = {k: (at_rest[k]["depth"] if k in at_rest else 0.0) + rest["links"][k]["tolerance"] for k in near}
    widest = max(h0 - l0, widest)
    rec = {"type": j["type"], "limits": [j["lower"], j["upper"]], "reference": [l0, h0], "widest": widest,
           "floor": max(MIN_SHARE * widest, MIN_HINGE if j["type"] == "revolute" else rest["tolerance"]),
           "tolerance": rest["tolerance"], "rest": blocked(rest, child, [0.0], {k: math.inf for k in fused}),
           "open": [k for k, v in rest["links"].items() if k not in group and not v["watertight"]],
           "neighbors": sorted(near), "rest_overlap": {k: v["depth"] for k, v in fused.items() if v["deep"]},
           "tests": [], "achieved": None, "reductions": None}
    if rec["rest"] or rec["open"]:
        return rec
    for n in range(REDUCTIONS + 1):
        lo, hi = l0 * SHRINK ** n, h0 * SHRINK ** n
        if n and hi - lo < rec["floor"]:
            break
        qs = directions(lo, hi)
        in_time(deadline)
        rep = tools.penetration(meshes, {child: j}, tools.sweep_poses(joints, links, held, child, qs), carrier)
        rec["tests"].append({"n": n, "interval": [lo, hi], "blocked": blocked(rep, child, qs, allow)})
        if rec["tests"][-1]["blocked"] is None:
            rec["achieved"], rec["reductions"] = [lo, hi], n
            break
    return rec


def span(pinned):
    """The span of pinned, the entry of control/ranges.json of a joint: the widest interval that it had at a
    round's end; 0.0 without one."""
    return float(pinned[1] - pinned[0]) if pinned else 0.0


def clearances(copy, doc, joints, links, ranges, deadline=math.inf, meshes=None):
    """{child: clearance record} of every hinge and slide of the copy, from the references of ranges; OutOfTime when
    the search runs past deadline. meshes: tools.link_meshes of the copy, loaded here without them."""
    meshes = meshes if meshes is not None else tools.link_meshes(copy)
    if sorted(meshes) != sorted(links):
        raise ValueError(f"the mesh nodes {sorted(links)} load as the meshes {sorted(meshes)}")
    full, held = {c: J.full(j) for c, j in joints.items()}, J.holders(doc)
    return {c: clearance(meshes, full, links, held, c, [j["lower"], j["upper"]], deadline,
                         span(ranges.get(f"{c}|{j['type']}")))
            for c, j in full.items() if j["type"] not in J.STATIC}


def run_sim(folder, doc, binary, joints, sha, intervals, deadline):
    """The report of harpor.physics.sim_check on the copy (see the module docstring), or {code, error} when it gave
    none. intervals: {link: [lower, upper]} to execute; deadline: when the check's time is up."""
    from harpor.physics import align

    try:
        python = shlex.split(os.environ.get("HARPOR_MUJOCO", ""))
    except ValueError as e:
        return {"code": "sim_unavailable", "error": f"HARPOR_MUJOCO cannot be split like a shell: {e}"}
    if not python:
        return {"code": "sim_unavailable", "error": "HARPOR_MUJOCO, the python of envs/mujoco, is not set"}
    model, out, file = folder / "model.glb", folder / "sim", folder / "intervals.json"
    align.write_glb(model, J.write_joints(doc, J.transform(joints, np.eye(4), "S")), binary)
    write_json(file, intervals)
    left = deadline - time.time()
    if left <= 0:
        return {"code": "sim_timeout", "error": "the other checks used all of the check's time"}
    cmd = [*python, "-m", "harpor.physics.sim_check", "--glb", str(model), "--out", str(out), "--asset-sha", sha,
           "--intervals", str(file)]
    from harpor.agent import physics_review

    control = folder.parent.parent
    if physics_review.enabled(control):  # the materials of the judge's frames: VoMP's, moved onto these links
        summary = physics_review.simulation_summary(control, model, folder / "properties")
        cmd += ["--summary", str(summary)]
        left = max(0.01, deadline - time.time())
    with open(folder / "sim.log", "w") as log:
        try:
            code = tools._run(cmd, log, left, cwd=REPO, env={**os.environ, "PYTHONPATH": str(REPO),
                                                                 "PYTHONSAFEPATH": "1",
                                                                 "HARPOR_HULL_CACHE": str(control / "hulls")})
        except subprocess.TimeoutExpired:
            return {"code": "sim_timeout", "error": f"MuJoCo ran past the {left:.0f} s left of the check"}
        except OSError as e:
            return {"code": "sim_unavailable", "error": f"HARPOR_MUJOCO does not start: {e}"}
    rep = read_json(out / "report.json")
    if code or not isinstance(rep, dict):
        return {"code": "sim_unavailable", "error": f"HARPOR_MUJOCO exited with {code} without a report"}
    if "error" in rep:
        return {**rep, "code": "sim_unavailable" if str(rep["error"]).startswith(MISSING) else "compile_error"}
    return rep


def problems(joints, links):
    """J.validate's problems of a joint set, and one for joints in a frame other than W."""
    out = J.validate(joints, links)
    if not out and any(j["frame"] != "W" for j in joints.values()):
        out.append("the joints must be in frame W, as set_joint stores them")
    return out


def _step(report, name, fn, *args):
    """fn(*args), or None after its failure went to the report's errors. OutOfTime goes on to run."""
    try:
        return fn(*args)
    except OutOfTime:
        raise
    except Exception as e:  # noqa: BLE001 - a host check on agent-made files must not stop the others
        report["errors"].append(f"{name}: {type(e).__name__}: {e}")
        return None


def run(folder, sha, original, ranges, deadline):
    """The articulation steps of check on folder/candidate.glb (see the module docstring), before assess."""
    from harpor.physics import align

    copy = folder / "candidate.glb"
    report = {"version": VERSION, "sha256": sha, "links": [], "joints": {}, "problems": [], "bad_names": None,
              "surface": surface.compare(copy, original), "carriers": {}, "clearance": {}, "sim": {}, "errors": []}
    try:
        doc, binary = align.read_glb(copy)
        joints, links, held = J.read_joints(doc), J.mesh_nodes(doc), J.holders(doc)
    except Exception as e:  # noqa: BLE001 - a GLB whose joints cannot be read is the agent's to fix
        report.update(problems=[f"the joints cannot be read: {type(e).__name__}: {e}"],
                      sim={"skipped": "the joints are not a valid tree"})
        return report
    report.update(links=links, joints=joints, problems=problems(joints, links))
    try:
        align.safe_links(links)
    except ValueError as e:
        report["bad_names"] = str(e)
    if report["problems"]:
        report["sim"] = {"skipped": "the joints are not a valid tree in frame W"}
        return report
    if joints:
        report["carriers"] = _step(report, "carriers", tools.carriers, joints, links, held) or {}
    try:
        meshes = tools.link_meshes(copy)
    except Exception:  # noqa: BLE001 - the clearance step reports the same fault as its own
        meshes = None
    if meshes is not None:
        report["wheels"] = wheel_check(folder, joints, report["carriers"], meshes)
    try:
        report["clearance"] = _step(report, "clearance", clearances, copy, doc, joints, links, ranges, deadline,
                                    meshes) or {}
    except OutOfTime as e:
        report["sim"] = {"code": "sim_timeout", "error": str(e)}
        return report
    if report["bad_names"]:
        report["sim"] = {"skipped": "the link names are not file names"}
    elif all(j["type"] == "fixed" for j in joints.values()):
        report["sim"] = {"skipped": "no hinge or slide"}
    else:
        intervals = {c: rec["achieved"] for c, rec in report["clearance"].items() if rec["achieved"]}
        report["sim"] = (_step(report, "simulation", run_sim, folder, doc, binary, joints, sha, intervals, deadline)
                         or {"skipped": "the simulation step failed"})
    return report


def wheel_check(folder, joints, carriers, meshes):
    """harpor.agent.wheels.check of the copy's wheels, with the session's up hint (control/physics/config.json up,
    when the judge is set up). A failure of it is the report's wheels {error}, not a failed step: the wheel check
    adds findings, and its own fault must not stop a round."""
    try:
        up = (read_json(folder.parent.parent / "physics" / "config.json") or {}).get("up")
        return wheels.check({c: J.full(j) for c, j in joints.items()}, carriers, meshes, up)
    except Exception as e:  # noqa: BLE001 - see the docstring
        return {"error": f"{type(e).__name__}: {e}"}


def failed(report):
    """Whether a step of a report failed (see the module docstring), so that it must not be cached."""
    return (bool(report["errors"]) or "error" in report["surface"] or "error" in report.get("sim", {})
            or (report.get("lidar") or {}).get("status") == "error")


def floors_hold(report, ranges):
    """Whether a cached articulation report's floors rest on the widest spans of ranges now."""
    clear = report.get("clearance") or {}
    now = {k: max(c["limits"][1] - c["limits"][0], span(ranges.get(f"{k}|{c['type']}"))) for k, c in clear.items()}
    return now == {k: c.get("widest") for k, c in clear.items()}


def pin(control, report, ranges):
    """Write the references of the report's hinges and slides to control/ranges.json where they are new or wider
    than its entries: each entry is the widest interval that the joint had at a round's end, which sets the floor
    of a later, narrower range (clearance)."""
    new = {f"{k}|{c['type']}": c["reference"] for k, c in (report.get("clearance") or {}).items()}
    new = {k: v for k, v in new.items() if k not in ranges or v[1] - v[0] > span(ranges[k])}
    if new:
        write_json(Path(control) / "ranges.json", {**ranges, **new})


def check(glb, control, original, timeout=HOST_CHECK_TIMEOUT_S, pin_ranges=False):
    """The report of the GLB at glb (see the module docstring), with cached, whether it came from the cache. A
    refinement's is {version, sha256, key, surface, lidar?, errors, findings, scope, outcome, seconds, cached}; an
    articulation's adds links, joints, problems, bad_names, carriers, clearance, sim and records. original:
    root/original.glb. timeout: seconds for an articulation's check, of which MuJoCo gets what the other steps left.
    pin_ranges: write this check's references to control/ranges.json (pin; an articulation's check at a round's
    end). Raises OSError when glb is not a regular file."""
    t0 = time.time()
    data = tools.read_file(glb)
    sha = hashlib.sha256(data).hexdigest()
    folder = Path(control) / "validate" / sha[:16]
    articulation, ranges = mode_of(control) == "articulation", read_ranges(control)
    lid = lidar_geometry.manifest(control)
    key = {"version": VERSION, "glb": sha}
    if lid is not None:  # the LiDAR check compares with the original: its bytes and the evidence are in the key too
        key.update(original=tools.sha256(original), lidar=lid.get("key"), lidar_mode=lid.get("mode"))
    report = read_json(folder / "report.json")
    hit = (isinstance(report, dict) and report.get("sha256") == sha and report.get("key") == key
           and (not articulation or floors_hold(report, ranges)))
    if not hit:
        shutil.rmtree(folder, ignore_errors=True)
        folder.mkdir(parents=True)
        (folder / "candidate.glb").write_bytes(data)
        if articulation:
            report = {**run(folder, sha, original, ranges, t0 + timeout), "key": key}
        else:
            report = {"version": VERSION, "sha256": sha, "key": key,
                      "surface": surface.compare(folder / "candidate.glb", original), "errors": []}
        if lid is not None:
            report["lidar"] = lidar_geometry.evaluate(folder / "candidate.glb", control, original)
        if articulation:
            report.update(assess(requirements(control), report))
        else:
            found = checks(report)
            report.update(findings=found, scope=scope(found), outcome=outcome(found))
        report["seconds"] = round(time.time() - t0, 2)
        if not failed(report):
            write_json(folder / "report.json", report)
    if pin_ranges and articulation:
        pin(control, report, ranges)
    return {**report, "cached": hit}


def clearance_finding(link, rec):
    """The finding of a clearance record (see the module docstring), None for a link that keeps its range."""
    unit = "rad" if rec["type"] == "revolute" else "m"

    def where(b):
        return (f"q = {b['q']:.4g} {unit}, where {b['inside_share']:.1%} of the samples of the moving links lie "
                f"inside {b['worst_other_link']}, {b['max_depth']:.3g} m deep at most")

    if rec["rest"]:
        return finding("rest_collision", link, rec["rest"]["inside_share"], 0.0,
                       f"at rest, {where(rec['rest'])}, beyond the tolerance of {rec['tolerance']:.3g} m")
    if rec["open"]:
        return finding("clearance_missing", link, rec["open"], [],
                       f"not closed, so inside and outside are unknown: {', '.join(rec['open'][:8])}; the check closes "
                       f"holes up to {tools.MAX_HOLE:.0%} of a part's size itself, so these have a larger hole or edges "
                       "in three or more faces: close them")
    if rec["achieved"] is None:
        last = rec["tests"][-1]
        return finding("axis_blocked", link, last["interval"], rec["reference"],
                       f"no interval passed after {last['n']} reductions; the last is blocked at "
                       f"{where(last['blocked'])}")
    if rec["reductions"]:
        return finding("range_blocked", link, rec["achieved"], rec["reference"],
                       f"the joint's range is blocked at {where(rec['tests'][0]['blocked'])}; it passed after "
                       f"{rec['reductions']} reduction{'s' if rec['reductions'] > 1 else ''} by 2/3: narrow the "
                       f"range to an interval that is clear")
    reach = rec["achieved"][1] - rec["achieved"][0]
    if reach < rec["floor"]:
        return finding("range_short", link, reach, rec["floor"],
                       f"the span is under the retained span: {MIN_SHARE} of the widest range that this joint has had "
                       f"({rec.get('widest', rec['reference'][1] - rec['reference'][0]):.4g} {unit}) and "
                       + (f"{math.degrees(MIN_HINGE):g} degrees for a hinge" if unit == "rad" else
                          f"the tolerance of {rec['tolerance']:.3g} m for a slide"))
    return None


def checks(report):
    """The findings of a report's steps, each without its requirement: the surface's and the LiDAR scorer's, and an
    articulation's joints, link names, clearance and MuJoCo."""
    out = []
    if report.get("problems"):
        out.append(finding("invalid_joints", measured=len(report["problems"]), expected=0,
                           why="; ".join(report["problems"][:3])))
    if report.get("bad_names"):
        out.append(finding("bad_link_name", why=report["bad_names"]))
    if "error" in report["surface"]:
        out.append(finding("surface_error", why=report["surface"]["error"]))
    out += [finding(**{k: f.get(k) for k in ("code", "link", "measured", "expected", "why")})
            for f in report["surface"].get("findings", [])]
    out += [f for f in (clearance_finding(k, rec) for k, rec in (report.get("clearance") or {}).items()) if f]
    sim = report.get("sim") or {}
    if "error" in sim:
        out.append(finding(sim.get("code", "compile_error"), why=sim["error"]))
    out += [finding(**{k: f.get(k) for k in ("code", "link", "measured", "expected", "why")})
            for f in sim.get("findings", [])]
    out += [finding(**{k: f.get(k) for k in ("code", "link", "measured", "expected", "why", "counts")})
            for w in (report.get("wheels") or {}).values() if isinstance(w, dict) for f in w.get("findings", [])]
    out += [finding(**{k: f.get(k) for k in ("code", "measured", "expected", "why", "counts")})
            for f in (report.get("lidar") or {}).get("findings", [])]
    return out + [finding("validation_error", why=e) for e in report["errors"]]


def link_of(r):
    """The link of a requirement: its found part, else the reserve of a part that the split did not find (the
    name of the link that an agent may create for it with add_part). None without either."""
    if r.get("status") == "found":
        return r.get("part")
    return r.get("reserve") if r.get("status") == "not_found" else None


def requirement_findings(r, report):
    """The findings that a requirement with a link (link_of) adds (see the module docstring)."""
    link, rid, want = link_of(r), r["id"], r.get("joint")
    if link not in report["links"]:
        if r.get("status") == "found":
            return [finding("link_missing", link, None, link, "no mesh node has the name of the found part", rid)]
        return [finding("part_missing", link, None, link,
                        f"the split did not find this part ({r.get('prompt')!r}) and no mesh node has its "
                        f"reserved name; cut it from its parent with add_part --name {link}", rid)]
    j = report["joints"].get(link)
    if not isinstance(j, dict):
        return [finding("joint_missing", link, None, want, "the part has no joint; set it with set_joint", rid)]
    if j.get("type") not in (("revolute", "prismatic") if want == "unknown" else (want,)):
        return [finding("joint_type_mismatch", link, j.get("type"), want,
                        "the joint's type is not the requirement's, which cannot change", rid)]
    out, carrier = [], report.get("carriers") or {}
    # The requirement's parent, or any of its parents: the links of a parent part with several copies (parts.json).
    allowed = [p for p in (r.get("parents") or [r.get("parent")]) if p in report["links"]]
    if allowed and carrier.get(j.get("parent"), j.get("parent")) not in {carrier.get(p, p) for p in allowed}:
        out.append(finding("parent_mismatch", link, j.get("parent"), allowed if len(allowed) > 1 else allowed[0],
                           "the part hangs on a part that does not move with the requirement's parent"
                           + (" or with any of its parents" if len(allowed) > 1 else "")
                           + "; give it that parent, or a part fixed to it", rid))
    short = reduced(r, report)
    if short and short["span"] < short["floor"]:
        out.append(finding("range_short", link, short["span"], short["floor"],
                           f"the achieved span is under {MIN_SHARE} of the requirement's target of "
                           f"{short['target']:.4g} rad (and {math.degrees(MIN_HINGE):g} degrees): the part must move "
                           f"through more of what it does", rid))
    area = report["surface"].get("links", {}).get(link)
    if area and area["native"] > 0 and area["kept"] < KEPT * area["native"]:
        out.append(finding("surface_assignment", link, area["kept"] / area["native"], KEPT,
                           "share of its own native surface that the part's link keeps", rid))
    return out


def reduced(r, report):
    """{span, target, share, floor} of a requirement whose achieved span is short of its test min_span by more than
    SPAN_TOL, else None. The target is the part list's estimate of the part's full travel, so it is graded and not
    a hard test: a span of at least floor (MIN_SHARE of the target, and MIN_HINGE) still meets the requirement,
    which is then reduced, and one under it is range_short (requirement_findings)."""
    clear, target = (report.get("clearance") or {}).get(link_of(r)), (r.get("test") or {}).get("min_span")
    ran = clear["achieved"] if clear else None
    if not ran or not target or ran[1] - ran[0] + SPAN_TOL >= target:
        return None
    return {"span": ran[1] - ran[0], "target": target, "share": (ran[1] - ran[0]) / target,
            "floor": max(MIN_SHARE * target, MIN_HINGE)}


def trajectory(r, report):
    """The states of a requirement's link in the MuJoCo report of this candidate ([] without one)."""
    sim = report.get("sim") or {}
    if sim.get("asset_sha256") != report["sha256"]:
        return []
    return next((x.get("states") or [] for x in sim.get("joints") or [] if x.get("link") == link_of(r)), [])


def measured(r, report):
    """What a record measured: the joint's type, its clearance and the trajectory's states."""
    link = link_of(r)
    j = report["joints"].get(link)
    out = {"type": j.get("type") if isinstance(j, dict) else None}
    c = (report.get("clearance") or {}).get(link)
    if c:
        out.update(reference=c["reference"], achieved=c["achieved"], reductions=c["reductions"])
    short = reduced(r, report)
    if short:
        out["reduced"] = {k: short[k] for k in ("span", "target", "share")}
    return {**out, "states": len(trajectory(r, report))}


def counts(f):
    """Whether a finding decides anything: surface findings never do (report only), and a LiDAR finding only when its
    counts field says so (lidar_geometry: sculpt mode, verified)."""
    if f["code"].startswith("surface_"):
        return False
    return bool(f.get("counts", True))


def outcome(findings, evidence=None):
    """Without evidence, a refinement's outcome: fail when a finding counts, else pass. With evidence (whether the
    requirement's link has a trajectory), a record's (see the module docstring): fail, inconclusive or pass."""
    codes = [f["code"] for f in findings if counts(f)]
    if evidence is None:
        return "fail" if codes else "pass"
    if any(c not in INCONCLUSIVE for c in codes):
        return "fail"
    return "pass" if evidence and not codes else "inconclusive"


def scope(findings):
    """The scope of a set of findings (see the module docstring)."""
    codes = [f["code"] for f in findings if counts(f)]
    if "sim_unavailable" in codes:
        return NONE
    kinds = {SCOPE.get(c, LOCAL) for c in codes}
    return next((k for k in (STRUCTURAL, LOCAL) if k in kinds), NONE)


def record(r, measures=None):
    """A requirement's record, unassessed until assess gives it findings and an outcome."""
    link = link_of(r)
    return {"requirement": r["id"], "target": [link] if link else [], "kind": r.get("kind"),
            "joint": r.get("joint"), "text": r.get("text"), "required": bool(r.get("required", True)),
            "action": r.get("action"), "initial_state": (r.get("scope") or {}).get("start"),
            "measured": measures or {}, "findings": [], "outcome": "unassessed"}


def assess(requirements, report):
    """{records, findings, scope, outcome} of an articulation report's steps under requirements (see the module
    docstring)."""
    owner = {link_of(r): r["id"] for r in requirements if link_of(r)}
    findings = [{**f, "requirement": owner.get(f["link"])} for f in checks(report)]
    records, required = [], []
    for r in requirements:
        link, keep = link_of(r), bool(r.get("required", True))
        own = requirement_findings(r, report) if link else []
        rec = {**record(r, measured(r, report)), "findings": own + [f for f in findings if f["requirement"] == r["id"]]}
        if not link or (not keep and link not in report["links"]):
            rec.update(findings=[], outcome="unassessed")
        else:
            rec["outcome"] = outcome(rec["findings"], len(trajectory(r, report)) >= MIN_STATES)
        if link and keep:
            findings += own
            required.append(rec)
        records.append(rec)
    lidar_open = any(counts(f) for f in findings if f["code"].startswith("lidar_"))
    ok = (all(rec["outcome"] == "pass" for rec in required) and not lidar_open
          and not any(SCOPE.get(f["code"], LOCAL) == STRUCTURAL for f in findings if counts(f)))
    return {"records": records, "findings": findings, "scope": scope(findings), "outcome": "pass" if ok else "fail"}


def _not_finished(pick, findings, expected="complete"):
    """The why of not_finished: how the round handed off its pick, with the agent's reason or open defect, and what
    is open."""
    how = (f"the round finished as {pick['verdict']}" if pick["source"] == "finish" else
           f"the round ended without finish, so its newest {pick['source']} was taken")
    if pick["source"] != "export" and pick.get("reason"):  # an export's reason is the controller's
        how += f": {pick['reason']}"
    review = "review_articulation" if expected == "articulated" else "review"
    return how + ("; the other findings are open" if any(counts(f) for f in findings) else
                  f"; the checks passed, so review it with {review} and finish {expected}")


def round_report(control, report, pick, errors=()):
    """The report of a build or repair round (controller.check_round; paper A.3). report: check's report of the
    round's pick (select_deliverable's, in the copy of controller.store_candidate), or None when nothing was checked,
    and then every requirement of an articulation's control/parts.json is unassessed. The round adds a
    validation_error for each of errors (a host step that raised), no_candidate when it left no valid GLB (pick None
    or fallback_original), and not_finished when its verdict is not one of FINISHED for the session's mode
    (needs_review, an articulation's unchanged, or a checkpoint or export taken without finish). Its outcome is pass
    only when check's is and nothing was added; its scope counts the added findings."""
    mode = mode_of(control)
    if report is None:
        report = {"version": VERSION, "sha256": None, "surface": {}, "errors": [], "findings": [], "outcome": "fail"}
        if mode == "articulation":
            report["records"] = [record(r) for r in requirements(control)]
    added = [finding("validation_error", why=e) for e in errors]
    expected = FINISHED[mode][0]
    if pick is None or pick["source"] == "fallback_original":
        added.append(finding("no_candidate", why="the round left no valid GLB: no finish, checkpoint or export that "
                                                 "passes the controller's checks"))
    elif pick["verdict"] not in FINISHED[mode]:
        added.append(finding("not_finished", measured=pick["verdict"], expected=expected,
                             why=_not_finished(pick, report["findings"] + added, expected)))
    findings = report["findings"] + added
    ok = report["outcome"] == "pass" and not added
    return {**report, "findings": findings, "scope": scope(findings), "outcome": "pass" if ok else "fail"}


def label(f):
    """A finding's scope (SCOPE), or "report only" for a finding that does not count (a surface finding, an
    informational LiDAR one)."""
    return SCOPE.get(f["code"], LOCAL) if counts(f) else REPORT_ONLY


def ranked(findings):
    """findings in the order of LABELS, structural first, each label in its own order."""
    return sorted(findings, key=lambda f: LABELS.index(label(f)))


def _json(x):
    """x as JSON: ASCII, floats to 4 significant digits, every string cut to MAX_TEXT characters first."""
    def short(v):
        if isinstance(v, float):
            return float(f"{v:.4g}")
        if isinstance(v, str):
            return v[:MAX_TEXT]
        if isinstance(v, (list, tuple)):
            return [short(y) for y in v]
        return {str(k)[:MAX_TEXT]: short(y) for k, y in v.items()} if isinstance(v, dict) else v

    return json.dumps(short(x), sort_keys=True)


def _cap(lines, limit=MAX_FEEDBACK):
    """lines as text of at most limit characters: the lines that fit, then how many more the report has."""
    out, size = [], 0
    for k, line in enumerate(lines):
        if size + len(line) + 1 > limit - 80:
            out.append(f"... and {len(lines) - k} more lines, all in the report")
            break
        out.append(line)
        size += len(line) + 1
    return "\n".join(out) + "\n"


def feedback(report):
    """The report as text for the agent's next prompt: its outcome and scope; every finding, structural ones first and
    report-only ones last, with its measured and expected values (and in an articulation its requirement and link);
    an articulation's requirement outcomes and measures; the boxes of the surface that is gone; and the LiDAR regions.
    At most MAX_FEEDBACK characters, and the same text for the same report. Requirement text, which can come from the
    photo, and the names and reasons of the agent appear only as JSON (_json), which json.dumps keeps ASCII."""
    found = ranked(report["findings"])
    head = f"candidate sha256 {report['sha256'][:12]}" if report["sha256"] else "no candidate checked"
    lines = [f"{head}: outcome {report['outcome']}, scope {report['scope']}",
             f"findings ({len(found)}), structural first, report-only ones last:" if found else "findings: none"]
    for f in found:
        where = (f", requirement {_json(f.get('requirement'))}, link {_json(f.get('link'))}"
                 if f.get("requirement") or f.get("link") else "")
        lines.append(f"- {label(f)} {f['code']}{where}: measured {_json(f['measured'])}, expected "
                     f"{_json(f['expected'])}; {_json(f['why'])}")
    if "records" in report:
        lines.append("requirements:" if report["records"] else "requirements: none")
        lines += [f"- {_json(r['requirement'])} {_json(r['text'])}, link {_json(r['target'][0] if r['target'] else None)}"
                  f", {_json(r['kind'])} {_json(r['joint'])}{'' if r['required'] else ', not required'}: {r['outcome']}; "
                  f"measured {_json(r['measured'])}" for r in report["records"]]
    regions = report["surface"].get("lost_regions") or []
    if regions:
        lines.append("surface that is gone, boxes in W (compare with original/original.glb):")
        lines += [f"- min {_json(x['min'])}, max {_json(x['max'])}, share {_json(x['share'])}" for x in regions]
    lid = report.get("lidar") or {}
    if lid.get("regions"):
        lines.append(f"lidar ({(lid.get('mode') or {}).get('effective')}): {lid['status']}, {lid.get('resolved', 0)} "
                     f"of {lid.get('targets', 0)} host-verifiable targets resolved; by region (gains on reserved "
                     "returns, meters):")
        lines += [f"- {x['id']} {x['status']}: gain {_json(x['gain_m'])}, coverage {_json(x['coverage'])}"
                  for x in lid["regions"]]
    return _cap(lines)
