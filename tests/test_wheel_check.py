"""The host's wheel check (harpor.agent.wheels) and how its findings reach the host check (harpor.agent.validate).

A wheel of radius R and width 2 HALF turns about W's y axis at height R, under a frame; a bracket of two side plates
and a top plate holds it. Up is +z.
"""
import json
import math

import numpy as np
import pytest
import trimesh

from harpor.agent import validate as V
from harpor.agent import wheels as Wh

pytest.importorskip("rtree")  # the clearance search's inside test, in the full check
from test_validate import report, requirement, write_parts  # noqa: E402

R, HALF = 0.1, 0.02
UP = [0.0, 0.0, 1.0]
JOINT = {"version": 1, "frame": "W", "parent": "frame", "type": "revolute", "lower": -math.pi, "upper": math.pi,
         "origin": [0.0, 0.0, R], "axis": [0.0, 1.0, 0.0]}
CARRIERS = {"frame": "frame", "wheel": "wheel"}


def wheel(sections=64):
    c = trimesh.creation.cylinder(radius=R, height=2 * HALF, sections=sections)
    c.apply_transform(trimesh.transformations.rotation_matrix(math.pi / 2, [1, 0, 0]))  # its axis onto y
    c.apply_translation([0, 0, R])
    return c


def box(lo, hi):
    return trimesh.creation.box(bounds=np.array([lo, hi], float))


def bracket():
    """Two side plates 4 mm beside the tire, from under the axle to above the wheel, and a top plate."""
    y0, y1 = HALF + 0.004, HALF + 0.008
    return trimesh.util.concatenate([box([-0.02, y0, R - 0.01], [0.02, y1, 2 * R + 0.03]),
                                     box([-0.02, -y1, R - 0.01], [0.02, -y0, 2 * R + 0.03]),
                                     box([-0.03, -y1, 2 * R + 0.02], [0.03, y1, 2 * R + 0.03])])


def frame():
    return box([-0.3, -0.2, 2 * R + 0.03], [0.3, 0.2, 2 * R + 0.08])


def split(mesh, deg=40.0):
    """(the faces within deg of straight up from the axle, the rest) of a wheel mesh."""
    c = mesh.triangles_center - [0, 0, R]
    top = np.degrees(np.arctan2(np.abs(c[:, 0]), c[:, 2])) < deg
    return mesh.submesh([np.flatnonzero(top)], append=True), mesh.submesh([np.flatnonzero(~top)], append=True)


def findings(meshes, joint=None, up=UP):
    out = Wh.check({"wheel": joint or JOINT}, CARRIERS, meshes, up)
    return [(f["code"], f.get("counts", True)) for f in out["wheel"]["findings"]] if "wheel" in out else None


def test_a_clean_wheel_in_its_bracket_passes():
    m = Wh.check({"wheel": JOINT}, CARRIERS, {"frame": trimesh.util.concatenate([frame(), bracket()]),
                                             "wheel": wheel()}, UP)["wheel"]
    assert m["findings"] == []
    assert m["r"] == pytest.approx(R, rel=0.02) and m["width"] == pytest.approx(2 * HALF, rel=0.1)
    assert m["tilt_deg"] < 1 and m["off_centre"] < 0.001 and m["extra"] < 0.01


def test_bracket_plates_in_the_wheel_are_extra_surface():
    """The plates do not go around the axle, so they are not part of the round shape: they would turn with the wheel."""
    got = findings({"frame": frame(), "wheel": trimesh.util.concatenate([wheel(), bracket()])})
    assert got == [("wheel_extra_surface", True)]


def test_a_piece_of_the_tire_in_the_frame_counts_and_a_piece_that_no_part_holds_does_not():
    piece, rest = split(wheel())
    assert findings({"frame": trimesh.util.concatenate([frame(), bracket(), piece]), "wheel": rest}) == [
        ("wheel_surface_elsewhere", True)]
    # Gone from every part: the reconstruction did not capture it, so it is reported, but it fails nothing.
    assert findings({"frame": trimesh.util.concatenate([frame(), bracket()]), "wheel": rest}) == [("wheel_gap", False)]


def test_a_joint_off_the_wheels_axle_or_centre_wobbles():
    meshes = {"frame": trimesh.util.concatenate([frame(), bracket()]), "wheel": wheel()}
    t = math.radians(10)
    assert findings(meshes, {**JOINT, "axis": [math.sin(t), math.cos(t), 0.0]}) == [("wheel_axis_tilted", True)]
    assert findings(meshes, {**JOINT, "origin": [0.012, 0.0, R]}) == [("wheel_off_centre", True)]


def test_only_what_the_exports_call_a_wheel_is_checked():
    """No up hint, no check. A caster's fork (a vertical full-turn hinge that carries the wheel), a seat on a vertical
    hinge and a bar on a horizontal one high above the floor are not wheels (harpor.physics.mjcf.wheel_shape)."""
    meshes = {"frame": trimesh.util.concatenate([frame(), bracket()]), "wheel": wheel()}
    assert Wh.check({"wheel": JOINT}, CARRIERS, meshes, None) == {}
    fork = {**JOINT, "origin": [0.0, 0.0, 2 * R + 0.03], "axis": [0.0, 0.0, 1.0]}
    joints = {"fork": fork, "wheel": {**JOINT, "parent": "fork"}}
    split_meshes = {"frame": frame(), "fork": bracket(), "wheel": wheel()}
    out = Wh.check(joints, {"frame": "frame", "fork": "fork", "wheel": "wheel"}, split_meshes, UP)
    assert sorted(out) == ["wheel"] and out["wheel"]["findings"] == []
    seat = box([-0.15, -0.15, 2 * R + 0.08], [0.15, 0.15, 2 * R + 0.4])
    crank = box([-0.1, -0.01, 2 * R + 0.1], [0.1, 0.01, 2 * R + 0.12])
    others = {"seat": {**JOINT, "origin": [0.0, 0.0, 2 * R + 0.08], "axis": [0.0, 0.0, 1.0]},
              "crank": {**JOINT, "origin": [0.0, 0.0, 2 * R + 0.11]}}
    meshes = {"frame": trimesh.util.concatenate([frame(), bracket()]), "wheel": wheel(), "seat": seat, "crank": crank}
    assert Wh.wheels({**others, "wheel": JOINT}, meshes, UP).keys() == {"wheel"}


def wheel_report(found):
    """A host report of the wheel on its frame, before assess: its clearance passed, MuJoCo ran it, and the wheel
    check found found."""
    states = [{"t": 0.25 * k} for k in range(3)]
    return report(joints={"wheel": JOINT}, links=("frame", "wheel"),
                  clearance={"wheel": {"type": "revolute", "limits": [-math.pi, math.pi],
                                       "reference": [-math.pi, math.pi], "rest": None, "open": [], "tests": [],
                                       "achieved": [-math.pi, math.pi], "reductions": 0, "floor": 1.0}},
                  sim={"asset_sha256": "a" * 64, "joints": [{"link": "wheel", "states": states}], "findings": []},
                  wheels={"wheel": {"findings": found}})


def test_wheel_findings_fail_the_wheels_requirement_and_a_gap_is_report_only():
    extra = {"code": "wheel_extra_surface", "link": "wheel", "measured": 0.2, "expected": 0.08, "why": "plates"}
    gap = {"code": "wheel_gap", "link": "wheel", "measured": 3, "expected": 0, "why": "not captured", "counts": False}
    req = requirement(part="wheel")
    a = V.assess([req], wheel_report([extra]))
    assert [r["outcome"] for r in a["records"]] == ["fail"] and (a["scope"], a["outcome"]) == ("local", "fail")
    assert [(f["code"], f["requirement"]) for f in a["findings"]] == [("wheel_extra_surface", "r1")]
    a = V.assess([req], wheel_report([gap]))
    assert [r["outcome"] for r in a["records"]] == ["pass"] and (a["scope"], a["outcome"]) == ("none", "pass")
    assert [V.label(f) for f in a["findings"]] == ["report only"]
    assert "wheel_gap" in V.feedback({**wheel_report([gap]), **a})
    # A fault of the wheel check stops nothing.
    assert V.checks(report(wheels={"error": "ValueError: x"})) == []


def test_the_host_check_measures_the_wheels_with_the_sessions_up_hint(tmp_path, monkeypatch):
    """The full check of a candidate whose wheel holds its bracket: the wheel check runs on the check's link meshes,
    with the up hint of control/physics/config.json, and its finding is the wheel's. Without the hint it does not run."""
    monkeypatch.delenv("HARPOR_MUJOCO", raising=False)
    meshes = {"frame": frame(), "wheel": trimesh.util.concatenate([wheel(), bracket()])}
    glb = write_parts(tmp_path / "work" / "candidate.glb", meshes, {"wheel": JOINT})
    original = write_parts(tmp_path / "original.glb", meshes)
    control = tmp_path / "control"
    control.mkdir()
    (control / "manifest.json").write_text(json.dumps({"mode": "articulation"}))
    r = V.check(glb, control, original)
    assert "wheels" not in r or r["wheels"] == {}
    (control / "physics").mkdir()
    (control / "physics" / "config.json").write_text(json.dumps({"up": UP}))
    (control / "validate").rename(control / "validate_old")  # a new check, not the cached report
    r = V.check(glb, control, original)
    assert [f["code"] for f in r["findings"] if f["code"].startswith("wheel_")] == ["wheel_extra_surface"]
    assert r["wheels"]["wheel"]["extra"] > Wh.EXTRA
