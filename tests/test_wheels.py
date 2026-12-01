"""Wheels and other full-turn hinges in the physics exports (harpor.physics.mjcf, urdf and usd)."""

import json
import xml.etree.ElementTree as ET

import numpy as np
import pytest
from test_physics import hull_parts

from harpor import frames

PI = 3.14159265


def cart(tmp_path, wheel_range=PI, tilt_deg=0.0, crank=False):
    """A 0.8 x 0.5 x 0.1 m base (z 0.15 to 0.25, frame S) on two fixed wheels (radius 0.1 m at x = -0.3, axle along
    +y) and two swivel casters at x = 0.3: a fork (a 6 cm block from 0.125 m up to the base) that swivels about the
    vertical line through x = 0.3, and its wheel (radius 0.06 m), whose axle is 2 cm from that line toward +x. Every
    wheel is 4 cm wide. wheel_range is every wheel's and swivel's upper limit (lower is minus it). crank adds a
    0.2 x 0.02 x 0.02 m bar 5 cm above the base, on a full-turn hinge along y. tilt_deg then turns the whole cart about
    y, so that the fixed wheels go up, as an object that stands tilted in S. A summary of 500 kg/m^3 with friction 0.6,
    so that every link gets a hull inertial. Returns (glb, summary)."""
    trimesh = pytest.importorskip("trimesh")
    from harpor.parts.joints import write_joints
    from harpor.physics.align import read_glb, write_glb

    width, fork_bottom = 0.04, 0.125

    def wheel(r, center, axis):
        c = trimesh.creation.cylinder(radius=r, height=width, sections=48)
        z = np.array([0.0, 0.0, 1.0])
        a = np.asarray(axis, float) / np.linalg.norm(axis)
        v = np.cross(z, a)
        R = np.eye(3) if np.linalg.norm(v) < 1e-9 else trimesh.transformations.rotation_matrix(
            np.arccos(z @ a), v)[:3, :3]
        c.vertices = c.vertices @ R.T + center
        return c

    def block(size, center):
        b = trimesh.creation.box(size)
        b.apply_translation(center)
        return b

    parts = {"base": block([0.8, 0.5, 0.1], [0, 0, 0.2]),
             "fixed_wheel_1": wheel(0.1, [-0.3, -0.3, 0.1], [0, 1, 0]),
             "fixed_wheel_2": wheel(0.1, [-0.3, 0.3, 0.1], [0, 1, 0])}
    joints = {}
    full = {"version": 1, "frame": "S", "type": "revolute", "lower": -wheel_range, "upper": wheel_range}
    for k, y in (("fixed_wheel_1", -0.3), ("fixed_wheel_2", 0.3)):
        joints[k] = {**full, "parent": "base", "origin": [-0.3, y, 0.1], "axis": [0, 1, 0]}
    off, axle = np.array([0.02, 0.0]), [0.0, 1.0, 0.0]
    for i, y in ((1, -0.3), (2, 0.3)):
        h = 0.15 - fork_bottom
        at = [0.3 + off[0], y + off[1], 0.06]
        parts[f"fork_{i}"] = block([0.06, 0.06, h], [0.3 + off[0] / 2, y + off[1] / 2, fork_bottom + h / 2])
        parts[f"swivel_wheel_{i}"] = wheel(0.06, at, axle)
        joints[f"fork_{i}"] = {**full, "parent": "base", "origin": [0.3, y, 0.15], "axis": [0, 0, 1]}
        joints[f"swivel_wheel_{i}"] = {**full, "parent": f"fork_{i}", "origin": at, "axis": axle}
    if crank:
        parts["crank"] = block([0.2, 0.02, 0.02], [0, 0, 0.3])
        joints["crank"] = {**full, "parent": "base", "origin": [0, 0, 0.3], "axis": [0, 1, 0]}
    if tilt_deg:
        T = trimesh.transformations.rotation_matrix(np.radians(tilt_deg), [0, 1, 0])
        for m in parts.values():
            m.apply_transform(T)
        for j in joints.values():
            j["origin"], j["axis"] = (T[:3, :3] @ j["origin"]).tolist(), (T[:3, :3] @ j["axis"]).tolist()
    scene = trimesh.Scene()
    for name, m in parts.items():
        scene.add_geometry(trimesh.Trimesh(frames.w_to_gltf(m.vertices), m.faces, process=False),
                           node_name=name, geom_name=name)
    scene.export(tmp_path / "cart.glb")
    doc, binary = read_glb(tmp_path / "cart.glb")
    write_glb(tmp_path / "cart.glb", write_joints(doc, joints), binary)
    (tmp_path / "summary.json").write_text(json.dumps({"median": {"density_kg_m3": 500.0}, "friction": 0.6}))
    return tmp_path / "cart.glb", tmp_path / "summary.json"


def test_full_turn_is_a_revolute_range_of_two_pi():
    from harpor.parts.joints import full_turn

    assert full_turn({"type": "revolute", "lower": -3.14159, "upper": 3.14159})
    assert full_turn({"type": "revolute", "lower": 0.0, "upper": 6.3})
    assert not full_turn({"type": "revolute", "lower": -3.0, "upper": 3.0})
    assert not full_turn({"type": "prismatic", "lower": -4.0, "upper": 4.0})
    assert not full_turn({"type": "fixed"})


def test_wheels_turn_freely_and_collide_as_cylinders_on_their_axles(tmp_path):
    """Each wheel's collision is one narrow cylinder on its axle, in the wheel's mid-plane and as high as the axle
    is above the lowest point, and every full-turn hinge (wheels and swivels) has no limit and a motor that applies no
    torque at ctrl 0. A hull inertial of a wheel is as wide as the wheel."""
    mujoco = pytest.importorskip("mujoco")
    from harpor.physics.mjcf import EFFORT, FREE_TAU, WHEEL_TREAD_SHARE, build

    glb, summary = cart(tmp_path)
    mj = build(glb, summary, tmp_path / "mjcf", "cart", decompose=hull_parts)
    assert sorted(mj["wheels"]) == ["fixed_wheel_1", "fixed_wheel_2", "swivel_wheel_1", "swivel_wheel_2"]
    w = mj["links"]["fixed_wheel_1"]["wheel"]
    assert np.isclose(w["radius"], 0.1, atol=1e-3) and np.allclose(w["center"], [-0.3, -0.3, 0.1], atol=1e-3)
    assert np.isclose(w["half_width"], WHEEL_TREAD_SHARE * w["radius"] / 2) and np.isclose(w["mesh_half_width"], 0.02,
                                                                                          atol=2e-3)
    assert np.isclose(mj["links"]["swivel_wheel_1"]["wheel"]["radius"], 0.06, atol=1e-3)
    assert not any(mj["links"][k]["wheel"]["raised"] for k in mj["wheels"])
    assert np.isclose(mj["links"]["fixed_wheel_1"]["inertial"]["mass"], 500 * np.pi * 0.1 ** 2 * 0.04, rtol=0.03)
    assert all(mj["links"][k]["collision_hulls"] == 0 for k in mj["wheels"]) and mj["links"]["fork_1"]["collision_hulls"]
    assert all(j["continuous"] for j in mj["joints"])
    a = mj["actuators"]["fixed_wheel_1"]
    assert a["kind"] == "motor" and a["effort"] == EFFORT and np.isclose(a["damping"], a["inertia"] / FREE_TAU)
    m = mujoco.MjModel.from_xml_path(str(tmp_path / "mjcf" / "scene.xml"))
    g = m.geom("cart_wheel_fixed_wheel_1").id
    assert m.geom_type[g] == mujoco.mjtGeom.mjGEOM_CYLINDER and np.allclose(m.geom_size[g][:2], [w["radius"], w["half_width"]])
    j = m.joint("cart_fixed_wheel_1_joint").id
    k = m.actuator("cart_fixed_wheel_1_joint").id
    assert not m.jnt_limited[j] and m.actuator_gainprm[k][0] == 1 and not m.actuator_biasprm[k][:3].any()
    assert np.allclose(m.actuator_ctrlrange[k], [-EFFORT, EFFORT])
    # The joint check builds the same GLB with a position actuator on every hinge, and no wheel.
    sim = build(glb, summary, tmp_path / "sim", "cart", decompose=hull_parts, free_spin=False, wheels=False)
    assert sim["wheels"] == [] and {a["kind"] for a in sim["actuators"].values()} == {"position"}
    assert not any(j["continuous"] for j in sim["joints"])
    m = mujoco.MjModel.from_xml_path(str(tmp_path / "sim" / "scene.xml"))
    assert m.jnt_limited[m.joint("cart_fixed_wheel_1_joint").id]


def test_a_wheel_with_less_than_a_full_turn_keeps_its_hulls_and_its_position_actuator(tmp_path):
    pytest.importorskip("mujoco")
    from harpor.physics.mjcf import build

    glb, summary = cart(tmp_path, wheel_range=3.0)
    mj = build(glb, summary, tmp_path / "mjcf", "cart", decompose=hull_parts)
    assert mj["wheels"] == [] and mj["links"]["fixed_wheel_1"]["collision_hulls"] == 1
    assert mj["actuators"]["fixed_wheel_1"]["kind"] == "position"


def test_round_wheels_of_a_tilted_cart_are_raised_wheels_and_a_bar_is_not_a_wheel(tmp_path):
    """Tilted 6 degrees in S, the cart has its fixed wheels' axles 16 cm above its lowest point, too high for the
    height rule. Being round, they are raised wheels, with cylinders of their own radius. A bar on a full-turn hinge
    is not round: it keeps its hulls."""
    pytest.importorskip("mujoco")
    from harpor.physics.mjcf import build

    glb, summary = cart(tmp_path, tilt_deg=6.0, crank=True)
    mj = build(glb, summary, tmp_path / "mjcf", "cart", decompose=hull_parts)
    assert sorted(mj["wheels"]) == ["fixed_wheel_1", "fixed_wheel_2", "swivel_wheel_1", "swivel_wheel_2"]
    for k, radius, raised in (("fixed_wheel_1", 0.1, True), ("fixed_wheel_2", 0.1, True),
                              ("swivel_wheel_1", 0.06, False), ("swivel_wheel_2", 0.06, False)):
        w = mj["links"][k]["wheel"]
        assert w["raised"] == raised and np.isclose(w["radius"], radius, atol=2e-3), (k, w)
    assert mj["links"]["crank"]["collision_hulls"] and mj["actuators"]["crank"]["kind"] == "motor"


def test_urdf_and_usd_give_free_hinges_no_limit_and_wheels_a_cylinder(tmp_path):
    pytest.importorskip("mujoco")
    from harpor.physics import urdf, usd
    from harpor.physics.mjcf import build

    glb, summary = cart(tmp_path)
    build(glb, summary, tmp_path / "mjcf", "cart", decompose=hull_parts)
    urdf.build(glb, summary, tmp_path / "mjcf", tmp_path / "urdf", "cart")
    robot = ET.parse(tmp_path / "urdf" / "model.urdf").getroot()
    j = robot.find("joint[@name='fixed_wheel_1_joint']")
    assert j.get("type") == "continuous" and j.find("limit") is None and j.find("axis") is not None
    c = robot.find("link[@name='fixed_wheel_1']/collision")
    cyl = c.find("geometry/cylinder")
    assert np.isclose(float(cyl.get("radius")), 0.1, atol=1e-3) and np.isclose(float(cyl.get("length")), 0.01, atol=1e-3)
    # The link frame is at the joint's origin, the wheel's centre; rpy turns z onto the axle (+y).
    assert np.allclose([float(v) for v in c.find("origin").get("xyz").split()], 0, atol=1e-3)
    from scipy.spatial.transform import Rotation

    R = Rotation.from_euler("xyz", [float(v) for v in c.find("origin").get("rpy").split()]).as_matrix()
    assert np.allclose(R @ [0, 0, 1], [0, 1, 0], atol=1e-4)  # rpy has 6 digits
    assert urdf.check(tmp_path / "urdf")["missing"] == []

    pytest.importorskip("pxr")
    from pxr import Usd, UsdGeom

    usd.build(glb, summary, tmp_path / "mjcf", tmp_path / "usd", "cart")
    checked = usd.check(tmp_path / "usd", "cart")
    joints = {j["name"]: j for j in checked["joints"]}
    assert joints["fixed_wheel_1"]["lower"] is None and joints["fixed_wheel_1"]["upper"] is None
    stage = Usd.Stage.Open(str(tmp_path / "usd" / "cart.usd"))
    cyl = UsdGeom.Cylinder(stage.GetPrimAtPath("/cart/links/fixed_wheel_1/collisions/wheel"))
    assert cyl and np.isclose(cyl.GetRadiusAttr().Get(), 0.1, atol=1e-3) and cyl.GetAxisAttr().Get() == "X"
    M = np.array(cyl.ComputeLocalToWorldTransform(Usd.TimeCode.Default())).T  # USD matrices are row-vector
    assert np.allclose(M[:3, 3], [-0.3, -0.3, 0.1], atol=1e-3) and np.allclose(M[:3, :3] @ [1, 0, 0], [0, 1, 0], atol=1e-6)
