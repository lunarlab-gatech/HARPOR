"""Execute the joints of a candidate in MuJoCo (README.md note 10, paper A.5 and A.6).

    python -m harpor.physics.sim_check --glb model.glb --out DIR --asset-sha SHA [--intervals FILE] [--summary FILE]

model.glb is the candidate with its joints marked S, though they keep W's numbers (harpor.agent.validate writes
it). The model has a fixed base, zero gravity and no floor, so which way is up does not matter. DIR gets
summary.json, a stub with only a median density, so that every link's inertial is its hulls filled at 1000 kg/m^3,
or a copy of --summary, VoMP's materials moved onto the links (harpor.physics.material_transfer); mjcf/, the model
of harpor.physics.mjcf without textures and with a position actuator on every hinge (free_spin=False), at the
sliding friction FRICTION (the estimate stage, which gives the
object's friction, runs after the agent); and report.json. --asset-sha is the candidate's sha256, not model.glb's:
the report carries it, so that its states name the asset they came from (A.6). --intervals is a JSON file
{link: [lower, upper]} of the intervals to execute, the ones the clearance search achieved; without it every hinge
and slide runs over its own limits. Any failure writes {"error": ...} to report.json and exits 0, since the caller
reads the report. A GLB without a hinge or slide is not simulated: the report says skipped.

Execution, one joint at a time with the others at 0: the ctrl of its position actuator ramps linearly from rest to
the upper end of its interval, to the lower end and back to rest, each leg over 1 s and then held for 0.25 s. A
state {t, ctrl, q} is recorded every 0.25 s. The ctrl stays within the joint's limits, so an interval past a limit
is not reached. D is the asset's diagonal, and the tolerance is 5 degrees for a hinge and 0.005 D for a slide.
tracking: the end of a leg further than that from its target. unstable: a state that is not finite, a MuJoCo
warning, or q past a limit by more than that.

report.json holds asset_sha256, glb_sha256, runtime, diagonal_m, joints [{link, joint, type, unit, interval,
limits, tolerance, errors, states}], findings [{code, link, measured, expected, why}] and seconds. run() takes an
observe(m, d, name) callback that sees every recorded state (harpor.physics.supervise films the motion with it).
It runs in envs/mujoco and imports nothing from harpor.agent, so not harpor.agent.tools either.
"""

import argparse
import hashlib
import json
import shutil
import time
from pathlib import Path

import numpy as np

from harpor.parts import joints as joint_spec
from harpor.physics import mjcf

NAME = "object"
DENSITY = 1000.0  # kg/m^3, the stub summary's median
FRICTION = 0.6  # the sliding friction of every geom of the model
LEG_S, HOLD_S, STATE_S = 1.0, 0.25, 0.25  # a leg's ramp, its hold, and the time between recorded states
ANGLE_TOL, DIAG_TOL = np.radians(5.0), 0.005  # endpoint tolerances: a hinge's, and a slide's as a share of D


def finding(code, link, measured=None, expected=None, why=""):
    return {"code": code, "link": link, "measured": measured, "expected": expected, "why": why}


def diagonal(glb):
    """D: the diagonal of the box around every vertex of the GLB."""
    v = np.concatenate([m.vertices for _, m in mjcf.load_s(glb)])
    return float(np.linalg.norm(v.max(0) - v.min(0)))


def steps(m, seconds):
    return int(round(seconds / m.opt.timestep))


def warnings(m, d):
    """Names of the MuJoCo warnings raised since the last reset."""
    import mujoco

    return [mujoco.mjtWarning(i).name.removeprefix("mjWARN_") for i, w in enumerate(d.warning) if w.number]


def execute(m, d, name, interval, observe=None):
    """Run the joint name (and its actuator, of the same name) over interval [lower, upper] from rest, with the
    other actuators at 0 (see the module docstring). Returns (states, the ends [{target, q}], q's range seen)."""
    import mujoco

    mujoco.mj_resetData(m, d)
    mujoco.mj_forward(m, d)
    act, adr = m.actuator(name).id, m.jnt_qposadr[m.joint(name).id]
    ramp, hold, every = steps(m, LEG_S), steps(m, HOLD_S), steps(m, STATE_S)
    states, ends, seen = [], [], [0.0, 0.0]
    ctrl = 0.0

    def record():
        states.append({"t": float(d.time), "ctrl": float(ctrl), "q": float(d.qpos[adr])})
        if observe:
            observe(m, d, name)

    record()
    for target in (interval[1], interval[0], 0.0):
        start = ctrl
        for k in range(1, ramp + hold + 1):
            ctrl = start + (target - start) * min(k, ramp) / ramp
            d.ctrl[act] = ctrl
            mujoco.mj_step(m, d)
            q = float(d.qpos[adr])
            seen = [min(seen[0], q), max(seen[1], q)]
            if k % every == 0:
                record()
        ends.append({"target": float(target), "q": q})
    return states, ends, seen


def joint_record(m, d, joint, name, interval, D, observe=None):
    """(report entry, findings) of executing one hinge or slide. joint: its entry of mjcf.json joints; name: its
    joint and actuator."""
    link, hinge = joint["child"], joint["type"] == "revolute"
    tol, unit = (ANGLE_TOL, "rad") if hinge else (DIAG_TOL * D, "m")
    states, ends, seen = execute(m, d, name, interval, observe)
    errors = [abs(e["q"] - e["target"]) for e in ends]
    out = [finding("tracking", link, err, tol, f"q ends at {e['q']:.4g} {unit}, {err:.3g} {unit} from its target "
                                               f"{e['target']:.4g} {unit}")
           for e, err in zip(ends, errors) if err > tol]
    lo, hi = joint["range"]
    if seen[0] < lo - tol or seen[1] > hi + tol:
        out.append(finding("unstable", link, seen, [lo, hi], f"q reached [{seen[0]:.4g}, {seen[1]:.4g}] {unit}, past "
                                                            f"its limits [{lo:.4g}, {hi:.4g}]"))
    if not (np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all()) or warnings(m, d):
        out.append(finding("unstable", link, warnings(m, d), [], "the state is not finite or MuJoCo warned"))
    entry = {"link": link, "joint": name, "type": joint["type"], "unit": unit, "interval": list(interval),
             "limits": [lo, hi], "tolerance": tol, "errors": errors, "states": states}
    return entry, out


def runtime(m):
    import mujoco

    return {"mujoco": mujoco.__version__, "dt": float(m.opt.timestep), "fixed_base": True, "gravity": 0,
            "integrator": mujoco.mjtIntegrator(m.opt.integrator).name.removeprefix("mjINT_").lower(),
            "solver": mujoco.mjtSolver(m.opt.solver).name.removeprefix("mjSOL_"),
            "tolerance_angle_deg": float(np.degrees(ANGLE_TOL)), "tolerance_diag": DIAG_TOL}


def run(glb, out, asset_sha, intervals=None, summary=None, observe=None):
    """The report of one GLB (see the module docstring). intervals: {link: [lower, upper]}, or None for the limits.
    summary: material and inertial properties in the model's frame in place of the stub."""
    import mujoco

    start, out = time.time(), Path(out)
    report = {"asset_sha256": asset_sha, "glb_sha256": hashlib.sha256(Path(glb).read_bytes()).hexdigest()}
    joints, _ = joint_spec.load(glb)
    if not any(j.get("type") != "fixed" for j in joints.values()):
        return {**report, "skipped": "the GLB has no hinge or slide", "joints": [], "findings": []}
    out.mkdir(parents=True, exist_ok=True)
    if summary is None:
        (out / "summary.json").write_text(json.dumps({"median": {"density_kg_m3": DENSITY}}))
    else:
        shutil.copyfile(summary, out / "summary.json")
    shutil.rmtree(out / "mjcf", ignore_errors=True)
    # free_spin=False: a position actuator drives every hinge, a full-turn one too; wheels=False: the GLB keeps W's
    # numbers, so no axle is known to be horizontal.
    mj = mjcf.build(glb, out / "summary.json", out / "mjcf", NAME, FRICTION, fixed_base=True, textures=False,
                    free_spin=False, wheels=False)
    built = time.time()
    m = mujoco.MjModel.from_xml_path(str(out / "mjcf" / f"{NAME}.xml"))
    m.opt.gravity[:] = 0
    d = mujoco.MjData(m)
    D = diagonal(glb)
    executed, findings = [], []
    for j in mj["joints"]:
        link = j["child"]
        if link not in mj["actuators"] or (intervals is not None and link not in intervals):
            continue
        entry, found = joint_record(m, d, j, mj["actuators"][link]["name"],
                                    j["range"] if intervals is None else intervals[link], D, observe)
        executed.append(entry)
        findings += found
    return {**report, "runtime": runtime(m), "diagonal_m": D, "joints": executed, "findings": findings,
            "seconds": {"build": built - start, "total": time.time() - start}}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--glb", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--asset-sha", required=True, help="the candidate's sha256, which the report carries")
    ap.add_argument("--intervals", help="JSON {link: [lower, upper]} of the intervals to execute")
    ap.add_argument("--summary", help="predicted material and inertial properties in the model's frame")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    try:
        intervals = json.loads(Path(a.intervals).read_text()) if a.intervals else None
        report = run(a.glb, out, a.asset_sha, intervals, summary=a.summary)
    except Exception as e:  # noqa: BLE001 - the caller reads the report, so every failure goes there
        report = {"asset_sha256": a.asset_sha, "error": f"{type(e).__name__}: {e}"}
    (out / "report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps({k: report.get(k) for k in ("error", "skipped", "findings", "seconds") if k in report}))


if __name__ == "__main__":
    main()
