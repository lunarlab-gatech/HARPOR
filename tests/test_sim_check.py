import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from harpor import frames
from harpor.parts.joints import read_joints, write_joints
from harpor.physics import mjcf, sim_check
from harpor.physics.align import read_glb, write_glb

trimesh = pytest.importorskip("trimesh")
mujoco = pytest.importorskip("mujoco")

from test_physics import hull_parts  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
SHA = "c" * 64  # the candidate's sha256; model.glb has its own


@pytest.fixture
def hulls(monkeypatch):
    """One convex hull per link in place of CoACD, as the MJCF tests do."""
    build = mjcf.build
    monkeypatch.setattr(mjcf, "build", lambda *a, **k: build(*a, decompose=hull_parts, **k))


def box(size, center):
    b = trimesh.creation.box(size)
    b.apply_translation(center)
    return b


def write_parts(glb, meshes, joints):
    """glb with the mesh nodes {name: trimesh, its numbers those of S} and these joints, in frame S."""
    glb.parent.mkdir(parents=True, exist_ok=True)
    scene = trimesh.Scene()
    for name, m in meshes.items():
        scene.add_geometry(trimesh.Trimesh(frames.w_to_gltf(m.vertices), m.faces, process=False), node_name=name,
                           geom_name=name)
    scene.export(glb)
    doc, binary = read_glb(glb)
    write_glb(glb, write_joints(doc, joints), binary)
    return glb


def chest(tmp_path):
    """A 0.6 x 0.4 x 0.3 m body box, with a lid on top hinged on its back top edge to open upward by up to 1.5 rad
    and a drawer in its front that slides out along -y by up to 0.3 m. D is 0.797 m."""
    hinge = {"version": 1, "frame": "S", "parent": "body", "type": "revolute", "origin": [0.0, 0.2, 0.3],
             "axis": [-1.0, 0.0, 0.0], "lower": 0.0, "upper": 1.5}
    slide = {"version": 1, "frame": "S", "parent": "body", "type": "prismatic", "origin": [0.0, 0.0, 0.0],
             "axis": [0.0, -1.0, 0.0], "lower": 0.0, "upper": 0.3}
    return write_parts(tmp_path / "parts.glb", {"body": box([0.6, 0.4, 0.3], [0, 0, 0.15]),
                                                "lid": box([0.6, 0.4, 0.04], [0, 0, 0.32]),
                                                "drawer": box([0.5, 0.35, 0.1], [0, -0.02, 0.1])},
                       {"lid": hinge, "drawer": slide})


def report(out):
    return json.loads((out / "report.json").read_text())


def test_each_joint_follows_a_ramp_over_its_limits(tmp_path, hulls):
    # Without --intervals each joint runs over its own limits: to the upper end, to the lower end and back to rest,
    # each leg a 1 s ramp of the ctrl and a 0.25 s hold, with a state every 0.25 s.
    r = sim_check.run(chest(tmp_path), tmp_path / "sim", SHA)
    assert r["findings"] == [] and np.isclose(r["diagonal_m"], np.sqrt(0.6 ** 2 + 0.4 ** 2 + 0.34 ** 2))
    assert r["runtime"] == {"mujoco": mujoco.__version__, "dt": 0.002, "fixed_base": True, "gravity": 0,
                            "integrator": "euler", "solver": "NEWTON", "tolerance_angle_deg": 5.0, "tolerance_diag": 0.005}
    lid, drawer = r["joints"]
    assert (lid["link"], lid["unit"], lid["interval"], drawer["link"], drawer["unit"]) == ("lid", "rad", [0.0, 1.5],
                                                                                          "drawer", "m")
    ramp = np.r_[0, 0.25, 0.5, 0.75, 1, 1, 0.75, 0.5, 0.25, 0, np.zeros(6)]
    for j, top in ((lid, 1.5), (drawer, 0.3)):
        t, ctrl, q = (np.array([s[k] for s in j["states"]]) for k in ("t", "ctrl", "q"))
        assert np.allclose(t, np.arange(16) * 0.25) and np.allclose(ctrl, top * ramp)
        # Inside a ramp the joint trails the ctrl by (kv + damping) / kp times the rate, 2.4 / w s at any inertia
        # (less one time step, for the ctrl leads the state it acts on); at the end of each hold it is there.
        assert np.allclose(ctrl[2:5] - q[2:5], 2.4 / mjcf.OMEGA * top, rtol=0.05)
        assert np.abs(ctrl - q)[[5, 10, 15]].max() < 0.005 * top and max(j["errors"]) < 0.005 * top


def test_a_joint_that_ends_past_the_tolerance_fails_tracking(tmp_path, hulls):
    # The ctrl stays within the limits, so q stops at the upper limit of an interval that goes past it. 0.1 rad
    # (5.7 degrees) and 5 mm (0.0063 D) past are beyond the tolerances, 0.07 rad and 2 mm are not.
    glb = chest(tmp_path)
    D = np.sqrt(0.6 ** 2 + 0.4 ** 2 + 0.34 ** 2)
    out, intervals = tmp_path / "sim", tmp_path / "intervals.json"
    argv = ["--glb", str(glb), "--out", str(out), "--asset-sha", SHA, "--intervals", str(intervals)]
    intervals.write_text(json.dumps({"lid": [0.0, 1.6], "drawer": [0.0, 0.305]}))
    sim_check.main(argv)
    r = report(out)
    assert [(f["code"], f["link"]) for f in r["findings"]] == [("tracking", "lid"), ("tracking", "drawer")]
    lid, drawer = r["findings"]
    assert 0.1 <= lid["measured"] < 0.105 and np.isclose(lid["expected"], np.radians(5))
    assert 0.005 <= drawer["measured"] < 0.006 and np.isclose(drawer["expected"], 0.005 * D)
    assert all(max(j["errors"][1:]) < 0.01 for j in r["joints"])  # only the upper end is out of reach
    # The report names the candidate it came from, which is not model.glb.
    assert r["asset_sha256"] == SHA and r["glb_sha256"] == hashlib.sha256(glb.read_bytes()).hexdigest() != SHA
    intervals.write_text(json.dumps({"lid": [0.0, 1.57], "drawer": [0.0, 0.302]}))
    sim_check.main(argv)
    assert report(out)["findings"] == []
    # Only the links of the file run.
    intervals.write_text(json.dumps({"lid": [0.0, 0.5]}))
    sim_check.main(argv)
    (lid,) = report(out)["joints"]
    assert (lid["link"], lid["interval"], max(s["ctrl"] for s in lid["states"])) == ("lid", [0.0, 0.5], 0.5)


def test_a_glb_without_a_hinge_or_slide_is_not_simulated(tmp_path):
    # No joint, or only a fixed base and a fixed lid: nothing runs, and no model is built.
    rigid = write_parts(tmp_path / "rigid" / "parts.glb", {"body": box([0.6, 0.4, 0.3], [0, 0, 0.15])}, {})
    fixed = write_parts(tmp_path / "fixed" / "parts.glb", {"body": box([0.6, 0.4, 0.3], [0, 0, 0.15]),
                                                           "lid": box([0.6, 0.4, 0.04], [0, 0, 0.32])},
                        {"body": {"version": 1, "frame": "S", "parent": "world", "type": "fixed"},
                         "lid": {"version": 1, "frame": "S", "parent": "body", "type": "fixed"}})
    for glb in (rigid, fixed):
        r = sim_check.run(glb, glb.parent / "sim", SHA)
        assert r["skipped"] and (r["asset_sha256"], r["joints"], r["findings"]) == (SHA, [], [])
        assert not (glb.parent / "sim").exists()


def test_a_failure_writes_an_error_and_exits_0(tmp_path):
    # Joints still marked W fail in harpor.physics.mjcf. The command line runs in envs/mujoco, which cannot import
    # the agent's modules.
    glb = chest(tmp_path)
    doc, binary = read_glb(glb)
    write_glb(glb, write_joints(doc, {k: {**j, "frame": "W"} for k, j in read_joints(doc).items()}), binary)
    env = {**os.environ, "PYTHONPATH": str(REPO)}
    p = subprocess.run([sys.executable, "-m", "harpor.physics.sim_check", "--glb", str(glb), "--out",
                        str(tmp_path / "sim"), "--asset-sha", SHA], cwd=REPO, env=env, capture_output=True, text=True)
    assert p.returncode == 0, p.stderr
    r = report(tmp_path / "sim")
    assert set(r) == {"asset_sha256", "error"} and r["asset_sha256"] == SHA
    assert r["error"].startswith("ValueError: ") and "must be in frame S" in r["error"]
    code = "import sys; import harpor.physics.sim_check; print(sorted(m for m in sys.modules if m.startswith('harpor.agent')))"
    assert subprocess.run([sys.executable, "-c", code], cwd=REPO, env=env, capture_output=True, text=True).stdout == "[]\n"


def test_warnings_names_every_warning_raised(tmp_path):
    # Every MuJoCo warning raised since the last reset is reported, INERTIA too: no model here has a flex.
    m = mujoco.MjModel.from_xml_string('<mujoco><worldbody><body><joint/><geom size="0.1"/></body></worldbody></mujoco>')
    d = mujoco.MjData(m)
    assert sim_check.warnings(m, d) == []
    d.warning[mujoco.mjtWarning.mjWARN_INERTIA].number = 1
    d.warning[mujoco.mjtWarning.mjWARN_BADQACC].number = 1
    assert sim_check.warnings(m, d) == ["INERTIA", "BADQACC"]


def test_a_summary_gives_the_links_their_inertials_and_states_reach_observe(tmp_path, hulls):
    # --summary takes the place of the stub: here the links' rigid bodies of harpor.physics.material_transfer, as
    # harpor.physics.supervise passes them. observe sees each recorded state of each joint.
    from test_physics import fake_vomp_link

    from harpor.physics.material_transfer import combine_links

    glb = chest(tmp_path)
    grid = np.array(np.meshgrid(range(3), range(3), range(3), indexing="ij")).reshape(3, -1).T + 0.5
    for name, density in (("body", 600.0), ("lid", 300.0), ("drawer", 900.0)):
        fake_vomp_link(tmp_path / "props" / "vomp" / name, grid * 0.05, density, 0.05)
    (tmp_path / "summary.json").write_text(json.dumps(combine_links(tmp_path / "props", ["body", "lid", "drawer"],
                                                                    glb, "test")))
    seen = []
    r = sim_check.run(glb, tmp_path / "sim", SHA, {"lid": [0.0, 0.5]}, summary=tmp_path / "summary.json",
                      observe=lambda m, d, name: seen.append((name, float(d.time))))
    mj = json.loads((tmp_path / "sim" / "mjcf" / "mjcf.json").read_text())
    assert {k: v["source"] for k, v in mj["links"].items()} == {"body": "vomp", "lid": "vomp", "drawer": "vomp"}
    assert np.isclose(mj["links"]["lid"]["inertial"]["mass"], 27 * 0.05 ** 3 * 300.0)
    assert mj["friction"] == sim_check.FRICTION and r["findings"] == [] and [j["link"] for j in r["joints"]] == ["lid"]
    assert seen == [("object_lid_joint", s["t"]) for s in r["joints"][0]["states"]]
