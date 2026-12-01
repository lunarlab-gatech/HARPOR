"""The lidar stage (harpor/webapp/lidar.py) on synthetic bags of fake_steps' scene: a box filmed by a
camera that circles it, with a LiDAR fixed to the camera. All data is made here."""

import contextlib
import hashlib
import io
import json
import os
import struct
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

pytest.importorskip("rosbags")
from test_webapp_rosbag import CI, IMG, PC2, TFM, matrix, write_bag  # noqa: E402

from harpor.stage_a import lidar_scale, mvsam3d  # noqa: E402
import fake_steps as F  # noqa: E402
from harpor.webapp import lidar as L  # noqa: E402
from harpor.webapp import jobs, rosbag, steps  # noqa: E402

S0 = 1_749_907_120 * 10**9
LAG = 50_000_000  # every message is logged 50 ms after its stamp
CAM, LIDAR = "camera_optical_frame", "lidar"
CAMERA, POINTS, LIVOX = "/cam/image_rect", "/lidar/points", "/livox/lidar"
T_BASE_CAM = ((0.05, 0.0, 0.1), (-0.5, 0.5, -0.5, 0.5))  # optical axes from base_link's body axes
T_BASE_LIDAR = ((0.0, 0.02, 0.15), (0.0, 0.0, np.sin(np.pi / 12), np.cos(np.pi / 12)))  # turned 30 deg left
T_CAM_LIDAR = np.linalg.inv(matrix(*T_BASE_CAM)) @ matrix(*T_BASE_LIDAR)
SIZE = (96, 64)
TURN_DEG = 5.0  # a dynamic link turns the LiDAR this much further left at every frame


def lidar_link(i=0, turn=0.0):
    """base_link to the LiDAR at frame i: T_BASE_LIDAR turned i * turn degrees further left."""
    a = np.radians(30.0 + i * turn) / 2
    return T_BASE_LIDAR[0], (0.0, 0.0, np.sin(a), np.cos(a))


def cam_lidar(i=0, turn=0.0):
    """T_cam_lidar at frame i (lidar_link)."""
    return np.linalg.inv(matrix(*T_BASE_CAM)) @ matrix(*lidar_link(i, turn))


def picture(i, size):
    """A texture of 4x4 cells with a bright bar that moves right, so every frame is sharp."""
    w, h = size
    rng = np.random.default_rng(0)
    a = (rng.random((h // 4, w // 4, 3)) * 180 + 30).astype(np.uint8).repeat(4, 0).repeat(4, 1)
    a[h * 5 // 16:h * 10 // 16, (10 + 2 * i) % (w // 2):(10 + 2 * i) % (w // 2) + w * 5 // 24] = 240
    return a


def scene_points(i, n, size, step=1, k=1.0, T=T_CAM_LIDAR):
    """The scene's points that the camera of frame i (of n) sees, at every step-th pixel, in the LiDAR's
    frame (T: T_cam_lidar). k scales them in the camera's frame (k < 1: wrong points nearer than the
    scene)."""
    w, h = size
    depth, _, K, _ = F.render(w, h, F.SWEEP * i / max(n - 1, 1))
    v, u = np.mgrid[0:h:step, 0:w:step]
    d = depth[v, u]
    keep = d < F.FAR - 1e-6
    u, v, d = u[keep], v[keep], d[keep]
    X = k * np.stack([(u - K[0, 2]) / K[0, 0] * d, (v - K[1, 2]) / K[1, 1] * d, d, np.ones_like(d) / k], 1)
    return (X @ np.linalg.inv(T).T)[:, :3]


def behind(i, T, n):
    """n points 1 to 3 m behind the camera of frame i (no frame sees them), in the LiDAR's frame (T: T_cam_lidar)."""
    rng = np.random.default_rng(i)
    X = np.c_[rng.uniform(-1, 1, (n, 2)), rng.uniform(-3, -1, n), np.ones(n)]
    return (X @ np.linalg.inv(T).T)[:, :3]


def write_scene_bag(path, n=10, size=SIZE, dt=0.5, kind="points", tf="static", info=True, topic=CAMERA,
                    model="plumb_bob", lidar_clock_s=0.0, lidar_late_s=0.0, between=False, step=1, info_r=None,
                    around=0, restamped=False, cam=CAM, tf_late_s=0.0):
    """A ROS1 bag of fake_steps' scene: n rgb8 frames of topic at 1/dt Hz (frame i at the angle
    fake_steps.frame_angle gives it), the camera_info of the topic (K and P of fake_steps.intrinsics;
    D all zero for plumb_bob, else one coefficient of model; R info_r, else the identity) unless info
    is False, TF from base_link to the camera's frame cam (optical axes) and the LiDAR's frame (tf
    "static": /tf_static; "dynamic": the LiDAR's link on /tf at every frame from tf_late_s on, turned
    TURN_DEG further at each; None: none),
    and one LiDAR scan per frame, stamped as the frame (plus lidar_clock_s on the LiDAR's clock) and
    logged as it (plus lidar_late_s): the points the camera sees, in the LiDAR's frame. kind "points":
    a PointCloud2 without per-point times (between: another scan halfway to the next frame, of points
    at half the distance); "livox": a Livox CustomMsg as livox_ros_driver2 writes it, stamped at its
    timebase, its first point, 50 ms before the frame, whose points' times spread over 100 ms, plus
    points at half the distance 110 to 150 ms after the frame, which the window (at most +-100 ms) must
    drop; it is logged once it is swept, LAG after its last point. around: every scan also holds that
    many points behind the camera (behind), which only the clouds of the Inputs tab show. restamped: a
    Livox scan is logged LAG after its own stamp (its first point), as in a bag whose log times copy the
    header stamps."""
    w, h = size
    K = F.intrinsics(w, h)
    turn = TURN_DEG if tf == "dynamic" else 0.0

    def cloud(m, ns, X):
        cols = {"x": X[:, 0], "y": X[:, 1], "z": X[:, 2]}
        return m.cloud(ns, cols, [("x", "f4", 0), ("y", "f4", 4), ("z", "f4", 8)], 12, frame=LIDAR)

    def make(m):
        out = []
        if info:
            d = [0.0] * 5 if model == "plumb_bob" else [0.1, 0.0, 0.0, 0.0, 0.0]
            P = np.hstack([K, np.zeros((3, 1))])
            r = np.eye(3) if info_r is None else info_r
            out.append(("/cam/camera_info", CI, S0, m.info(S0, d, K, P, model=model, r=r, size=size)))
        links = [("base_link", cam, *T_BASE_CAM), ("base_link", LIDAR, *T_BASE_LIDAR)]
        if tf == "static":
            out.append(("/tf_static", TFM, S0, m.tf(S0, links)))
        elif tf == "dynamic":
            out.append(("/tf_static", TFM, S0, m.tf(S0, links[:1])))
        for i in range(n):
            ns = S0 + round(i * dt * 1e9)
            out.append((topic, IMG, ns + LAG, m.image(ns, picture(i, size), "rgb8", frame=cam)))
            if tf == "dynamic" and i * dt >= tf_late_s:
                out.append(("/tf", TFM, ns + LAG, m.tf(ns, [("base_link", LIDAR, *lidar_link(i, turn))])))
            head, log = ns + round(lidar_clock_s * 1e9), ns + LAG + round(lidar_late_s * 1e9)
            T = cam_lidar(i, turn)
            X = np.vstack([scene_points(i, n, size, step, T=T), behind(i, T, around)])
            if kind == "points":
                out.append((POINTS, PC2, log, cloud(m, head, X)))
                if between and i < n - 1:
                    half = round(dt * 5e8)
                    X2 = np.vstack([scene_points(i, n, size, step, 0.5, T), behind(i + n, T, around)])
                    out.append((POINTS, PC2, log + half, cloud(m, head + half, X2)))
            else:
                bad = scene_points(i, n, size, 2 * step, 0.5, T)
                pts = [(int(o), *x, 0x10) for o, x in zip(np.linspace(0, 99_000_000, len(X)), X)]
                pts += [(int(o), *x, 0x10) for o, x in zip(np.linspace(160_000_000, 200_000_000, len(bad)), bad)]
                first = head - 50_000_000
                late = first + LAG + round(lidar_late_s * 1e9) if restamped else log + 150_000_000
                out.append((LIVOX, m.livox, late, m.livox_msg(first, first, pts, frame=LIDAR)))
        return sorted(out, key=lambda x: x[2])

    return write_bag(path, make=make)


def set_job(J, **fields):
    job = json.loads((J / "job.json").read_text())
    job.update(fields)
    (J / "job.json").write_text(json.dumps(job))
    return job


def make_job(root, bag, lidar_topic=POINTS, camera=CAMERA, frames=None):
    """A rosbag job after da3, as the stages leave it: job.json, frames/topics.json
    (rosbag.image_topics), meta.json, stamps.json and pool.json, the frames in scene/images, fake_steps'
    masks, prep (mvsam3d.prep) and the fake DA3 (FAKE_DA3_SCALE, since the job has LiDAR)."""
    J = root / "job"
    (J / "frames").mkdir(parents=True)
    (J / "frames" / "topics.json").write_text(json.dumps(rosbag.image_topics(bag)))
    st = {}
    info = rosbag.probe(bag, camera, stamps_out=st)
    (J / "frames" / "stamps.json").write_text(json.dumps({"topic": camera, "clock": info["clock"], **st}))
    n = info["n_frames"]
    (J / "frames" / "meta.json").write_text(json.dumps({"times": [round(0.5 * i, 3) for i in range(n)]}))
    frames = list(range(n)) if frames is None else frames
    names = {str(i): f"f{i:05d}" for i in frames}
    (J / "frames" / "pool.json").write_text(json.dumps({"pool": frames, "names": names, "picks": {}}))
    (J / "scene" / "images").mkdir(parents=True)
    (J / "scene" / "sam3_box").mkdir()
    for i, _, rgb in rosbag.frames(bag, camera, keep=set(frames)):
        Image.fromarray(rgb).save(J / "scene" / "images" / f"{names[str(i)]}.png")
    (J / "job.json").write_text(json.dumps({
        "id": "20261021-120000-abcdef", "video": {"name": bag.name, "path": str(bag)},
        "source": {"kind": "rosbag", "topic": camera}, "lidar": {"kind": "rosbag", "topic": lidar_topic},
        "calibration": None, "prompt": "box", "slug": "box"}))
    for name in names.values():
        mask = F.render(*info_size(info), F.frame_angle(J, name))[1]
        Image.fromarray(mask.astype(np.uint8) * 255).save(J / "scene" / "sam3_box" / f"{name}.png")
    mvsam3d.prep(J / "scene", "sam3_box", J / "pool", 1024)
    F.da3(J)
    return J


def info_size(info):
    return info["width"], info["height"]


def upload(J, data, name="calib.json"):
    """The calibration as the server's PUT stores it: lidar/calibration/<name> and job.json "calibration"."""
    data = data if isinstance(data, str) else json.dumps(data)
    d = J / "lidar" / "calibration"
    d.mkdir(parents=True, exist_ok=True)
    for old in d.iterdir():
        old.unlink()
    (d / name).write_text(data)
    cal = {"name": name, "bytes": len(data), "sha256": hashlib.sha256(data.encode()).hexdigest(),
           **lidar_scale.read_calibration(data, name)}
    set_job(J, calibration=cal)


def scaled(J):
    rec = L.scale(J)
    assert rec == json.loads((J / "pool" / "lidar.json").read_text())
    return rec


def read_glb(data):
    """{node name: (N, 3) points, glTF axes} of a lidar.cloud_glb file (a path or bytes), read with struct and json
    as a glTF reader does, with its chunk layout, POINTS mode and the accessors' min and max checked."""
    data = data if isinstance(data, bytes) else Path(data).read_bytes()
    assert struct.unpack_from("<III", data) == (0x46546C67, 2, len(data))
    n, kind = struct.unpack_from("<II", data, 12)
    assert kind == 0x4E4F534A and n % 4 == 0
    doc = json.loads(data[20:20 + n])
    m, kind = struct.unpack_from("<II", data, 20 + n)
    assert kind == 0x004E4942 and m % 4 == 0 and 28 + n + m == len(data) and doc["buffers"][0]["byteLength"] <= m
    out = {}
    for node in doc["nodes"]:
        (prim,) = doc["meshes"][node["mesh"]]["primitives"]
        acc = doc["accessors"][prim["attributes"]["POSITION"]]
        view = doc["bufferViews"][acc["bufferView"]]
        assert prim["mode"] == 0 and (acc["componentType"], acc["type"]) == (5126, "VEC3") and "byteStride" not in view
        a = np.frombuffer(data, "<f4", 3 * acc["count"], 28 + n + view["byteOffset"]).reshape(-1, 3)
        assert a.min(0).tolist() == acc["min"] and a.max(0).tolist() == acc["max"]
        out[node["name"]] = a
    return out


def read_diff(data):
    """(_DIFF, row for row with read_glb's "diff"; the node's extras) of a lidar.cloud_glb file (a path or bytes)."""
    data = data if isinstance(data, bytes) else Path(data).read_bytes()
    n = struct.unpack_from("<I", data, 12)[0]

    def strict(x):
        raise AssertionError(f"{x} is not JSON")

    doc = json.loads(data[20:20 + n], parse_constant=strict)
    node = next(x for x in doc["nodes"] if x["name"] == "diff")
    (prim,) = doc["meshes"][node["mesh"]]["primitives"]
    acc = doc["accessors"][prim["attributes"]["_DIFF"]]
    assert (acc["componentType"], acc["type"]) == (5126, "SCALAR")
    view = doc["bufferViews"][acc["bufferView"]]
    assert acc["count"] == doc["accessors"][prim["attributes"]["POSITION"]]["count"] and "byteStride" not in view
    return np.frombuffer(data, "<f4", acc["count"], 28 + n + view["byteOffset"]), node["extras"]


def opencv(a):
    """glTF axes back to OpenCV camera axes (x right, y down, z forward)."""
    return np.asarray(a) * [1.0, -1.0, -1.0]


def cloud_files(J):
    return {p.name: p.read_bytes() for p in sorted((J / "lidar" / "cloud").glob("*.glb"))}


def failed(J):
    """The reason the stage gives; it also writes lidar.json with ok false and that reason."""
    with pytest.raises(SystemExit) as e:
        L.scale(J)
    rec = json.loads((J / "pool" / "lidar.json").read_text())
    assert rec["ok"] is False and str(e.value) == f"no metric scale: {rec['reason']}"
    assert steps.guard("lidar", J) == f"LiDAR scale: {rec['reason']}" and not steps.done("lidar", J)
    return rec["reason"]


@pytest.fixture(scope="module")
def points_bag(tmp_path_factory):
    return write_scene_bag(tmp_path_factory.mktemp("bag") / "points.bag", between=True)


def test_tf_gives_the_scale_and_the_record(points_bag, tmp_path, capsys):
    """The bag's /tf_static links the camera to the LiDAR; the stage finds the scale that the fake DA3
    lacks (1 / 0.8) and records how it got there."""
    J = make_job(tmp_path, points_bag)
    assert F.run_scale(J / "pool", "f00000") == F.FAKE_DA3_SCALE  # the fake DA3's units per meter
    rec = scaled(J)
    assert rec["ok"] and rec["s"] == pytest.approx(1 / F.FAKE_DA3_SCALE, rel=0.01), rec["reason"]
    assert steps.done("lidar", J) and steps.guard("lidar", J) is None
    names = mvsam3d.view_names(J / "pool")
    assert [v["name"] for v in rec["views"]] == names and all(v["status"] == "used" for v in rec["views"])
    assert rec["combine"]["views_used"] == len(names) and rec["reason"] is None
    # Each view went on along the LiDAR's rays, from its origin in the camera frame (T_cam_lidar's translation).
    assert all(1 <= v["passes"] <= lidar_scale.RAY_PASSES and v["points_hidden"] >= 0 for v in rec["views"])
    assert all(v["points_grid"] == v["points_visible"] + v["points_hidden"] + v["points_twin"] for v in rec["views"])
    rays = json.loads((J / "lidar" / "samples.json").read_text())["info"]["rays"]
    assert sorted(rays) == sorted(p.stem for p in (J / "scene" / "images").glob("*.png"))
    assert all(np.allclose(r["origin"], T_CAM_LIDAR[:3, 3], atol=1e-6) and r["size"] == list(SIZE) for r in rays.values())
    assert sorted(p.stem for p in (J / "lidar" / "check").glob("*.jpg")) == names
    assert rec["source"] == {"kind": "rosbag", "file": "points.bag", "camera_topic": CAMERA, "topic": POINTS,
                             "type": "PointCloud2", "frame_id": LIDAR, "scans": 19, "cache": "miss"}
    ext = rec["extrinsic"]
    assert (ext["source"], ext["file"], ext["link"], ext["camera_axes"], ext["camera_axes_from"],
            ext["calibration_sha256"]) == ("tf", None, "static", "optical", "name", None)
    assert ext["chain"] == [CAM, "base_link", LIDAR] and np.allclose(ext["T_cam_lidar"], T_CAM_LIDAR, atol=1e-6)
    intr = rec["intrinsics"]
    assert intr["source"] == "/cam/camera_info: P (rectified)" and np.allclose(intr["K"], F.intrinsics(*SIZE))
    assert (intr["D"], intr["model"], intr["size"], intr["frame_size"]) == ([], None, list(SIZE), list(SIZE))
    assert np.allclose(intr["R"], np.eye(3))
    # Both clocks log 50 ms after the stamp: the header base. The scans have no per-point times, so each
    # frame takes the nearest scan (the one with its stamp, not the wrong one 0.25 s later); the period
    # is the step between the scans read, and the window (unused here) half of it, at most 100 ms.
    assert rec["time"] == {"base": "header", "window_ms": 100.0, "offset_ms": 0.0,
                           "log_minus_header_ms": {"camera": 50.0, "lidar": 50.0}, "log_minus_last_point_ms": None,
                           "scan_period_ms": 250.0, "scan_period_from": "scans", "point_times": False}
    assert rec["warnings"] == [] and rec["version"] == lidar_scale.VERSIONS["rosbag"] == 3 and rec["seconds"] > 0
    out = capsys.readouterr().out
    assert "PROGRESS 0.000" in out and "PROGRESS 1.000" in out and f"metric scale {rec['s']:.4f}" in out
    assert f"{names[0]}: used, " in out and "extrinsic from tf (camera_optical_frame <- base_link <- lidar, static)" in out

    # The samples are the frames' pixels: every true point lands where the camera sees it.
    with np.load(J / "lidar" / "samples.npz") as f:
        uvz = f[names[3]]
    depth = F.render(*SIZE, F.frame_angle(J, names[3]))[0]
    assert len(uvz) > 1000 and np.allclose(uvz[:, 2], depth[lidar_scale.pixel(uvz[:, 1]), lidar_scale.pixel(uvz[:, 0])],
                                           rtol=1e-4)

    # The same transform from an uploaded calibration (as T_lidar_cam): the cache key changes.
    upload(J, {"T_lidar_cam": np.linalg.inv(T_CAM_LIDAR).tolist()})
    cal = scaled(J)
    assert cal["s"] == pytest.approx(rec["s"], rel=1e-6) and cal["source"]["cache"] == "miss"
    ext = cal["extrinsic"]
    sha = json.loads((J / "job.json").read_text())["calibration"]["sha256"]
    assert (ext["source"], ext["file"], ext["chain"], ext["link"], ext["camera_axes"], ext["camera_axes_from"],
            ext["calibration_sha256"]) == ("calibration", "calib.json", None, None, "optical", "calibration", sha)
    assert np.allclose(ext["T_cam_lidar"], T_CAM_LIDAR, atol=1e-6) and steps.done("lidar", J)
    # Another calibration (or none) makes the record stale; the stage then makes a current one.
    upload(J, {"T_cam_lidar": T_CAM_LIDAR.tolist(), "time_offset_s": 0.0})
    assert not steps.done("lidar", J) and steps.guard("lidar", J) is None
    set_job(J, calibration=None)
    assert not steps.done("lidar", J)
    assert scaled(J)["extrinsic"]["source"] == "tf" and steps.done("lidar", J)


def test_clouds_of_a_rosbag(points_bag, tmp_path, monkeypatch):
    """Every pool view gets lidar/cloud/<view>.glb: its whole scan, also the points behind the camera, and the
    points that the scale used, which lie in the view's mask. Points outside the picture change nothing of the
    scale. With smaller limits the scan is cut, and every run writes the same bytes."""
    J = make_job(tmp_path, write_scene_bag(tmp_path / "around.bag", between=True, around=500))
    rec = scaled(J)
    assert rec["s"] == scaled(make_job(tmp_path / "plain", points_bag))["s"]
    names = mvsam3d.view_names(J / "pool")
    assert sorted(p.stem for p in (J / "lidar" / "cloud").glob("*.glb")) == names
    K = F.intrinsics(*SIZE)
    for v in rec["views"]:
        c = read_glb(J / "lidar" / "cloud" / f"{v['name']}.glb")
        scan, used = opencv(c["scan"]), opencv(c["used"])
        assert sorted(c) == ["da3", "diff", "scan", "used"] and len(used) == v["points_used"] > 100
        assert (scan[:, 2] < 0).sum() == 500 and len(scan) <= L.SCAN_POINTS  # behind the camera: glTF z > 0
        mask = np.array(Image.open(J / "scene" / "sam3_box" / f"{v['name']}.png")) > 0
        u, w = K[0, 0] * used[:, 0] / used[:, 2] + K[0, 2], K[1, 1] * used[:, 1] / used[:, 2] + K[1, 2]
        assert mask[lidar_scale.pixel(w), lidar_scale.pixel(u)].all(), v["name"]

    monkeypatch.setattr(L, "SCAN_KEEP", 300)
    monkeypatch.setattr(L, "SCAN_POINTS", 200)
    (J / "lidar" / "samples.json").unlink()  # the bag is read again
    small = scaled(J)
    first = cloud_files(J)
    assert small["s"] == rec["s"] and sorted(first) == [f"{n}.glb" for n in names]
    for v in small["views"]:
        c = read_glb(first[f"{v['name']}.glb"])
        assert len(c["scan"]) == 200 and len(c["used"]) == v["points_used"]
    assert scaled(J)["source"]["cache"] == "hit" and cloud_files(J) == first
    (J / "lidar" / "samples.json").unlink()
    assert scaled(J)["source"]["cache"] == "miss" and cloud_files(J) == first


def test_cloud_glb():
    """cloud_glb writes glTF axes (y up, the camera looking down -z), one node per set with points; a set without
    points, or a point that is not finite, is left out; trimesh reads the file as two point clouds."""
    trimesh = pytest.importorskip("trimesh")
    rng = np.random.default_rng(0)
    scan, used = rng.normal(size=(50, 3)), rng.normal(size=(4, 3))
    data = L.cloud_glb({"scan": scan, "used": used})
    got = read_glb(data)
    assert np.allclose(opencv(got["scan"]), scan, atol=1e-6) and np.allclose(opencv(got["used"]), used, atol=1e-6)
    scene = trimesh.load(io.BytesIO(data), file_type="glb")
    assert {k: (type(g).__name__, len(g.vertices)) for k, g in scene.geometry.items()} == {
        "scan": ("PointCloud", 50), "used": ("PointCloud", 4)}
    assert list(read_glb(L.cloud_glb({"scan": scan, "used": np.zeros((0, 3))}))) == ["scan"]
    assert read_glb(L.cloud_glb({"used": [[0.0, 0.0, 1.0], [np.nan, 0.0, 1.0]]}))["used"].tolist() == [[0, 0, -1]]
    assert L.cloud_glb({"scan": np.zeros((0, 3)), "used": np.zeros((0, 3))}) is None and L.cloud_glb({}) is None


def test_cloud_glb_nodes_of_the_comparison():
    """"da3" holds positions, and "diff" also _DIFF, row for row: a row that is not finite in either leaves both. An
    extras' None stays null, since NaN is not JSON. A file without the new nodes has the bytes that it always had."""
    trimesh = pytest.importorskip("trimesh")
    scan = np.arange(150.0).reshape(50, 3) / 7
    used = scan[:4] + 0.5
    assert hashlib.sha256(L.cloud_glb({"scan": scan, "used": used})).hexdigest() == (
        "f1c3786037b4a20dbf86838c23fdb93bb65baa95320a0aea60aa1a240fcc60d0")
    xyz = [[0.0, 0.0, 1.0], [np.nan, 0.0, 1.0], [1.0, 2.0, 3.0], [0.0, 1.0, 2.0], [0.0, 1.0, 4.0]]
    extras = {"s": 1.25, "median_m": None, "used": 0}
    data = L.cloud_glb({"scan": scan, "used": used, "da3": [[0.0, 0.0, 2.0], [np.inf, 0.0, 1.0]], "diff": xyz,
                        "diff_m": [0.01, 7.0, -0.02, np.nan, np.inf], "diff_extras": extras})
    got = read_glb(data)
    m, stored = read_diff(data)
    assert list(got) == ["scan", "used", "da3", "diff"] and stored == extras
    assert opencv(got["diff"]).tolist() == [[0, 0, 1], [1, 2, 3]] and m == pytest.approx([0.01, -0.02])
    assert opencv(got["da3"]).tolist() == [[0, 0, 2]]
    assert sorted(trimesh.load(io.BytesIO(data), file_type="glb").geometry) == ["da3", "diff", "scan", "used"]
    alone = L.cloud_glb({"diff": [[0.0, 0.0, 1.0]], "diff_m": [0.5], "diff_extras": extras})
    assert list(read_glb(alone)) == ["diff"] and read_diff(alone)[0].tolist() == [0.5]
    assert L.cloud_glb({"diff": np.zeros((0, 3)), "diff_m": [], "diff_extras": extras}) is None
    assert L.cloud_glb({"diff": [[np.nan, 0.0, 1.0]], "diff_m": [0.5], "diff_extras": extras}) is None


def plane_view():
    """A 64 x 48 view, its DA3 depth 1 m but for one hole, its mask the middle, and LiDAR samples on the pixels of one
    row, row for row with camera points whose x tells the rows apart: 1.30 m, 1.20 m and 1.25 m deep in the mask, 1.30
    m outside it, one on the hole, one that is not finite. Returns view_ratio's points and the camera points."""
    depth, mask = np.ones((48, 64)), np.zeros((48, 64), bool)
    depth[24, 30] = np.nan
    mask[8:40, 8:56] = True
    uvz = np.array([[20, 24, 1.30], [24, 24, 1.20], [28, 24, 1.25], [30, 24, 1.25], [2, 24, 1.30], [34, 24, np.nan]])
    xyz = np.c_[np.arange(6.0), np.zeros(6), uvz[:, 2]]
    return lidar_scale.view_ratio(uvz, (0, 0, 64, 48), depth, None, mask, min_points=1)[1], xyz


def test_view_diff_is_the_signed_gap_in_meters():
    """Without a baseline, each row's gap is z - s x DA3's depth: positive when the LiDAR reads farther. A point on
    DA3's hole, or not finite, has no row, and the points outside the mask have one but do not count in the median."""
    p, xyz = plane_view()
    assert p["used"].tolist() == [True, True, True, False, False]  # the hole's point has no r
    got = L.view_diff(xyz, p, 1.25)
    assert got["diff"][:, 0].tolist() == [0, 1, 2, 4]  # the rows of xyz, by points["index"]
    assert got["diff_m"] == pytest.approx([0.05, -0.05, 0.0, 0.05])
    assert got["diff_extras"] == {"s": 1.25, "median_m": pytest.approx(0.0), "used": 3}
    assert L.view_diff(xyz, p, 1.0)["diff_m"] == pytest.approx([0.3, 0.2, 0.25, 0.3])  # at another scale
    none = L.view_diff(xyz, {**p, "used": np.zeros(5, bool)}, 1.25)
    assert none["diff_extras"] == {"s": 1.25, "median_m": None, "used": 0} and len(none["diff"]) == 4
    json.dumps(none["diff_extras"], allow_nan=False)


def test_references_pick_the_scale_as_the_check_images_do():
    """The job's combined s, also for a view with its own, also on a failed record; else the view's own; else none."""
    views = [{"name": "a", "s": 1.3}, {"name": "b", "s": None}]
    assert L.references({"ok": True, "s": 1.25, "views": views}) == {"a": 1.25, "b": 1.25}
    assert L.references({"ok": False, "s": 1.25, "views": views}) == {"a": 1.25, "b": 1.25}
    assert L.references({"ok": False, "s": None, "views": views}) == {"a": 1.3}
    assert L.references({"ok": False, "s": None, "views": []}) == {}
    p, xyz = plane_view()
    assert L.compared({"a": (xyz, xyz)}, {"a": p}, {}, None) == {}  # neither: no nodes
    assert sorted(L.compared({"a": (xyz, xyz)}, {"a": p}, {"a": 1.25}, None)["a"]) == ["diff", "diff_extras", "diff_m"]


def test_da3_comes_only_with_a_diff_set(tmp_path):
    """The viewer draws DA3's surface only with a diff set. So a view with no points gets no file, and a view with a
    scan but no diff rows keeps its scan alone."""
    p, xyz = plane_view()
    depth = {"depth": np.ones((48, 64)), "crop": (0, 0, 64, 48)}
    empty, none = {**{k: v[:0] for k, v in p.items()}, **depth}, np.zeros((0, 3))
    clouds, points = {"a": (xyz, xyz), "b": (none, none), "c": (none, xyz)}, {"a": {**p, **depth}, "b": empty, "c": empty}
    camera = {"K": np.array([[60.0, 0.0, 32.0], [0.0, 60.0, 24.0], [0.0, 0.0, 1.0]]), "D": [], "model": None,
              "size": (64, 48)}
    parts = L.compared(clouds, points, dict.fromkeys(clouds, 1.25), dict.fromkeys(clouds, camera))
    assert len(parts["a"]["da3"]) == 48 * 64 and "da3" not in parts["b"] and "da3" not in parts["c"]
    assert L.write_clouds(tmp_path, clouds, points, parts) == ["a", "c"]
    assert list(read_glb(tmp_path / "a.glb")) == ["scan", "used", "da3", "diff"]
    assert list(read_glb(tmp_path / "c.glb")) == ["scan"]


def test_da3_surface_goes_through_the_crop_and_the_camera():
    """Each point of the surface projects to its DA3 pixel's source pixel, through the crop, at s x its depth. A pixel
    without depth is left out, and so is one that the lens cannot invert. The stride keeps at most DA3_POINTS, also on
    a grid whose rounded-up stride goes over the plain ratio (489 x 489 at stride 2 keeps 245 x 245 = 60,025), and its
    points keep their own pixels, over the whole grid."""
    h, w, crop, size = 30, 40, (20, 10, 420, 310), (460, 330)
    K = np.array([[300.0, 0.0, 230.0], [0.0, 300.0, 165.0], [0.0, 0.0, 1.0]])
    camera = {"K": K, "D": [-0.1, 0.01, 0.0, 0.0, 0.0], "model": "plumb_bob", "size": size}
    depth = 1 + np.arange(h * w, dtype=np.float32).reshape(h, w) / 1000
    depth[3, 4], depth[5, 6] = np.nan, 0
    X = L.da3_surface(depth, crop, camera, 1.5)
    assert X.dtype == np.float32 and len(X) == h * w - 2
    u, v, z, ok = lidar_scale.project(X, K, camera["D"], "plumb_bob", size)
    gu, gv = lidar_scale.source_to_grid(u, v, crop, (w, h))
    iu, iv = lidar_scale.pixel(gu), lidar_scale.pixel(gv)
    assert ok.all() and np.abs(gu - iu).max() < 1e-3 and np.abs(gv - iv).max() < 1e-3
    assert np.array_equal(z, X[:, 2]) and z == pytest.approx(1.5 * depth[iv, iu], rel=1e-6)
    h, w, step = 600, 800, 3  # 480,000 pixels: 200 x 267 stay at stride 3
    depth = 1 + np.arange(h * w, dtype=float).reshape(h, w) / 1e5
    X = L.da3_surface(depth, crop, camera, 1.5)
    u, v, z, ok = lidar_scale.project(X, K, camera["D"], "plumb_bob", size)
    gu, gv = lidar_scale.source_to_grid(u, v, crop, (w, h))
    iu, iv = lidar_scale.pixel(gu), lidar_scale.pixel(gv)
    assert ok.all() and np.abs(gu - iu).max() < 5e-3 and np.abs(gv - iv).max() < 5e-3
    assert np.unique(iu).tolist() == list(range(0, w, step)) and np.unique(iv).tolist() == list(range(0, h, step))
    assert len(X) == 200 * 267 and z == pytest.approx(1.5 * depth[iv, iu], rel=1e-6)
    K2, size2, D = np.array([[300.0, 0.0, 320.0], [0.0, 300.0, 240.0], [0.0, 0.0, 1.0]]), (640, 480), [-0.3, 0.0, 0.0, 0.0]
    gv, gu = np.mgrid[:48, :64].reshape(2, -1)
    u, v = lidar_scale.grid_to_source(gu, gv, (0, 0, 640, 480), (64, 48))
    good = lidar_scale.unproject(u, v, K2, D, "plumb_bob", size2)[2]
    X = L.da3_surface(np.ones((48, 64)), (0, 0, 640, 480), {"K": K2, "D": D, "model": "plumb_bob", "size": size2}, 1.0)
    pu, pv, _, seen = lidar_scale.project(X, K2, D, "plumb_bob", size2)
    assert 0 < good.sum() < 0.9 * len(good) and len(X) == good.sum()  # the frame's corners lie past the lens's fold
    assert seen.all() and np.hypot(pu - u[good], pv - v[good]).max() < 0.02
    camera = {"K": K, "D": [], "model": None, "size": size}
    for g in (489, 504):
        got = L.da3_surface(np.ones((g, g)), (0, 0, 460, 330), camera, 1.0)
        assert 0.3 * L.DA3_POINTS < len(got) <= L.DA3_POINTS, g
    assert len(L.da3_surface(np.ones((244, 245)), (0, 0, 460, 330), camera, 1.0)) == 244 * 245  # 59,780: every pixel


def test_clouds_compare_with_da3(points_bag, tmp_path, monkeypatch):
    """A bag's cloud holds DA3's surface at the job's s, on the scene, and the LiDAR's gap to it, near 0 since the fake
    DA3 is the scene times 0.8. Its rows are camera points of the samples, and the used points are among them. A view
    is compared at the combined s, not its own. With the combined s of a failed estimate the cloud uses that s; with
    no combined s, each view's own, so a failed scale can still be looked at."""
    J = make_job(tmp_path, points_bag)
    rec = scaled(J)
    K = F.intrinsics(*SIZE)
    assert len({v["s"] for v in rec["views"]}) > 1  # the views differ, so the choice of s shows
    for v in rec["views"]:
        f = J / "lidar" / "cloud" / f"{v['name']}.glb"
        c, (m, extras) = read_glb(f), read_diff(f)
        assert extras["s"] == rec["s"] and extras["used"] == v["points_used"] and abs(extras["median_m"]) < 0.02
        assert {tuple(x) for x in c["used"].tolist()} <= {tuple(x) for x in c["diff"].tolist()} and len(m) > len(c["used"])
        X = opencv(c["da3"])
        truth = F.render(*SIZE, F.frame_angle(J, v["name"]))[0]
        u, w = K[0, 0] * X[:, 0] / X[:, 2] + K[0, 2], K[1, 1] * X[:, 1] / X[:, 2] + K[1, 2]
        err = X[:, 2] / truth[lidar_scale.pixel(w), lidar_scale.pixel(u)] - 1
        assert len(X) == SIZE[0] * SIZE[1] and np.median(np.abs(err)) < abs(rec["s"] * F.FAKE_DA3_SCALE - 1) + 2e-3
    with monkeypatch.context() as patch:  # a combined s, on a record that is not ok
        patch.setattr(lidar_scale, "MIN_VIEWS", 100)
        low = failed(J)
        s = json.loads((J / "pool" / "lidar.json").read_text())["s"]
        assert low.startswith("LiDAR points cover the object") and s is not None
        assert all(read_diff(f)[1]["s"] == s for f in (J / "lidar" / "cloud").glob("*.glb"))
    monkeypatch.setattr(lidar_scale, "MAX_IQR_REL", -1.0)  # every view scattered: no combined s
    failed(J)
    rec = json.loads((J / "pool" / "lidar.json").read_text())
    assert rec["s"] is None
    for v in rec["views"]:
        assert read_diff(J / "lidar" / "cloud" / f"{v['name']}.glb")[1]["s"] == v["s"]


def test_scale_and_geometry_are_the_only_commands(tmp_path, capsys):
    with pytest.raises(SystemExit) as e:
        L.main(["clouds", "--job", str(tmp_path)])
    err = capsys.readouterr().err
    assert e.value.code == 2 and "invalid choice: 'clouds'" in err and "scale, geometry" in err


def test_rays_take_every_frame_of_the_samples():
    """_rosbag_samples gives each frame its ray and its cloud, so a frame without them is not left out."""
    intr = {"K": np.eye(3).tolist(), "D": [], "model": "plumb_bob", "size": [4, 4], "source": "test"}
    info = {"intrinsics": intr, "rays": {"f00000": {"origin": [0.0, 0.0, 0.0], "size": [4, 4]}}}
    xyz = np.zeros((1, 3))
    assert L.rays(info, {"f00000": (xyz, xyz)})["f00000"]["points"] is xyz
    with pytest.raises(KeyError, match="f00000"):
        L.rays(info, {})
    with pytest.raises(KeyError, match="intrinsics"):
        L.rays({}, {})


def test_a_dynamic_tf_link_and_a_livox_window(tmp_path):
    """The LiDAR's link only on /tf, turned TURN_DEG further at every frame: it is taken at each frame's
    time, so every frame's samples land on the scene. A Livox scan holds points at half the distance
    110 to 150 ms after the frame; the window, here at most +-100 ms (one scan a frame, 500 ms apart),
    leaves them out."""
    bag = write_scene_bag(tmp_path / "livox.bag", n=8, kind="livox", tf="dynamic", step=2)
    J = make_job(tmp_path, bag, lidar_topic=LIVOX)
    rec = scaled(J)
    assert rec["ok"] and rec["s"] == pytest.approx(1.25, rel=0.01), rec["reason"]
    assert (rec["extrinsic"]["link"], rec["extrinsic"]["chain"]) == ("dynamic", [CAM, "base_link", LIDAR])
    assert np.allclose(rec["extrinsic"]["T_cam_lidar"], cam_lidar(0), atol=1e-6)  # the first frame's
    assert rec["time"]["point_times"] is True and rec["time"]["base"] == "header" and rec["warnings"] == []
    assert rec["source"]["type"] == "CustomMsg"
    with np.load(J / "lidar" / "samples.npz") as f:  # only the true points: as many as the camera sees
        assert sorted(f.files) == [f"f{i:05d}" for i in range(8)]
        for n in f.files:
            i, uvz = int(n[1:]), f[n]
            assert len(uvz) == len(scene_points(i, 8, SIZE, 2, T=cam_lidar(i, TURN_DEG))), n
            depth = F.render(*SIZE, F.frame_angle(J, n))[0]  # each frame's own T puts them on the scene
            seen = depth[lidar_scale.pixel(uvz[:, 1]), lidar_scale.pixel(uvz[:, 0])]
            assert np.allclose(uvz[:, 2], seen, rtol=1e-4), n


def test_optical_axes_from_tf(tmp_path):
    """A camera frame named cam0 (Kalibr or EuRoC style) has no "optical" in its name, but its link from
    base_link is the standard body-to-optical rotation: the listing and the stage take optical axes from
    TF, and every view gets its points."""
    J = make_job(tmp_path, write_scene_bag(tmp_path / "cam0.bag", n=8, cam="cam0"))
    found = json.loads((J / "frames" / "topics.json").read_text())["topics"][0]
    assert (found["frame_id"], found["camera_axes"], found["camera_axes_from"], found["tf_links"]) == (
        "cam0", "optical", "tf", {POINTS: "static"})
    rec = scaled(J)
    assert rec["ok"] and rec["s"] == pytest.approx(1 / F.FAKE_DA3_SCALE, rel=0.01), rec["reason"]
    assert rec["combine"]["views_used"] == len(rec["views"]) == 8
    ext = rec["extrinsic"]
    assert (ext["camera_axes"], ext["camera_axes_from"]) == ("optical", "tf")
    assert ext["chain"] == ["cam0", "base_link", LIDAR] and np.allclose(ext["T_cam_lidar"], T_CAM_LIDAR, atol=1e-6)


def test_a_late_tf_link_is_listed(tmp_path):
    """The LiDAR's link is on /tf only from 5.5 s on. The listing reads all of /tf, so it lists the link
    that the stage finds, and Start passes (jobs.lidar_settings)."""
    bag = write_scene_bag(tmp_path / "late.bag", n=12, dt=1.0, tf="dynamic", tf_late_s=5.5)
    J = make_job(tmp_path, bag, frames=list(range(6, 12)))
    found = json.loads((J / "frames" / "topics.json").read_text())
    assert found["topics"][0]["tf_links"] == {POINTS: "dynamic"}
    assert [(e["parent"], e["child"], e["static"]) for e in found["tf"]] == [("base_link", CAM, True),
                                                                             ("base_link", LIDAR, False)]
    assert np.allclose(found["tf"][1]["T_parent_child"], matrix(*lidar_link(6, TURN_DEG)), atol=1e-6)  # its first value
    job = json.loads((J / "job.json").read_text())
    assert jobs.lidar_settings(J, job, {"topic": POINTS}) == {"kind": "rosbag", "topic": POINTS}
    rec = scaled(J)
    assert rec["ok"] and rec["s"] == pytest.approx(1 / F.FAKE_DA3_SCALE, rel=0.01), rec["reason"]
    assert (rec["extrinsic"]["link"], rec["warnings"]) == ("dynamic", [])



def test_a_tf_link_only_far_from_the_frames(tmp_path, monkeypatch):
    """The LiDAR's link is on /tf only from 5.5 s on, and the chosen frames are at 0 to 4 s, so their read
    windows hold no value of it. The listing lists the link, Start passes, and the stage takes the nearest
    value of all of /tf, with the warning that names how far it is. Before, the stage said that TF does not
    link the frames, against the listing."""
    monkeypatch.setattr(sys.modules[__name__], "TURN_DEG", 0.0)  # the link holds still, so its far value is right
    bag = write_scene_bag(tmp_path / "late.bag", n=12, dt=1.0, tf="dynamic", tf_late_s=5.5)
    J = make_job(tmp_path, bag, frames=list(range(5)))
    assert json.loads((J / "frames" / "topics.json").read_text())["topics"][0]["tf_links"] == {POINTS: "dynamic"}
    assert jobs.lidar_settings(J, json.loads((J / "job.json").read_text()), {"topic": POINTS})["topic"] == POINTS
    rec = scaled(J)
    assert rec["ok"] and rec["s"] == pytest.approx(1 / F.FAKE_DA3_SCALE, rel=0.01), rec["reason"]
    assert rec["extrinsic"]["link"] == "dynamic" and len(rec["warnings"]) == 1
    assert rec["warnings"][0].startswith(f"TF links {CAM} to {LIDAR} on /tf, and 5 of the 5 frames have no /tf value of "
                                         f"that link within {L.READ_S:g} s of their stamp (up to 6.00 s away)")

def test_a_dynamic_link_far_from_a_frame(monkeypatch):
    """A dynamic link is taken from the /tf values logged within each frame's read windows, nearest to its
    stamp; a frame whose windows hold none takes the nearest of all. A frame whose value is more than
    READ_S from its stamp gets a warning."""
    r = int(L.READ_S * 1e9)
    static = [("base_link", CAM, matrix(*T_BASE_CAM), True, 0)]

    def dynamic(k, stamp):
        return "base_link", LIDAR, matrix(*lidar_link(k, TURN_DEG)), False, stamp

    def run(logged, times, monkeypatch):
        """extrinsic over /tf values [(log_ns, edge)], with each frame's window around its time."""
        def transforms(reader, windows):  # rosbag.transforms: the static edges and /tf within the windows
            return static + [e for log, e in logged if any(a <= log < b for a, b in windows)]

        monkeypatch.setattr(rosbag, "open_bag", lambda path: contextlib.nullcontext())
        monkeypatch.setattr(rosbag, "transforms", transforms)
        warnings = []
        wins = {n: [(t - r, t + r)] for n, t in times.items()}
        ext, T = L.extrinsic("x.bag", CAM, LIDAR, POINTS, None, None, None, wins, times, warnings)
        assert ext["link"] == "dynamic" and ext["chain"] == [CAM, "base_link", LIDAR]
        return T, warnings

    # Values at S0 and S0 + 2 s: f00001's windows hold none, so it takes the nearest of all, 1 s away.
    times = {"f00000": S0 + 10**8, "f00001": S0 + 10**9, "f00002": S0 + 2 * 10**9}
    logged = [(S0 + k * 2 * 10**9, dynamic(k, S0 + k * 2 * 10**9)) for k in (0, 1)]
    T, warnings = run(logged, times, monkeypatch)
    assert np.allclose(T["f00000"], cam_lidar(0)) and np.allclose(T["f00001"], cam_lidar(0))
    assert np.allclose(T["f00002"], cam_lidar(1, TURN_DEG))
    assert warnings == ["TF links camera_optical_frame to lidar on /tf, and 1 of the 3 frames have no /tf value of "
                        "that link within 0.4 s of their stamp (up to 1.00 s away), so their T_cam_lidar may be "
                        "wrong; check their check images, or upload the calibration"]
    edges = static + [e for _, e in logged]
    assert L.link_gaps(edges, [CAM, "base_link", LIDAR], times) == {"f00000": 10**8, "f00001": 10**9, "f00002": 0}
    assert L.link_gaps(edges, [CAM, "base_link"], times) == dict.fromkeys(times, 0)  # a static link only

    # A TF publisher whose clock is 5 s ahead of the camera's: each frame still takes the value logged with
    # it (the nearest of all by stamp would be another frame's), and the warning shows the clocks disagree.
    times = {f"f{k:05d}": S0 + k * 10**9 for k in range(3)}
    logged = [(S0 + k * 10**9, dynamic(k, S0 + k * 10**9 + 5 * 10**9)) for k in range(3)]
    T, warnings = run(logged, times, monkeypatch)
    assert all(np.allclose(T[f"f{k:05d}"], cam_lidar(k, TURN_DEG)) for k in range(3))
    assert len(warnings) == 1 and "3 of the 3 frames" in warnings[0] and "(up to 5.00 s away)" in warnings[0]


def test_the_time_base(tmp_path):
    """A LiDAR on its own clock (5 s ahead): frames and scans are matched by log time, with a warning;
    time_offset_s in the calibration brings the header stamps back. The offset relates the header
    clocks, so it is not added to log times; a bag whose log times copy the header stamps needs it. In
    the log base a point's time goes to the log clock by its scan's last point: each scan is stamped at
    its first point and logged 250 ms later, 50 ms after its last point, so the stamp would put every
    point 200 ms after it was swept, and no frame would find its points."""
    bag = write_scene_bag(tmp_path / "clock.bag", n=8, kind="livox", lidar_clock_s=5.0, step=2)
    J = make_job(tmp_path, bag, lidar_topic=LIVOX)
    rec = scaled(J)
    assert rec["ok"] and rec["s"] == pytest.approx(1.25, rel=0.01), rec["reason"]
    assert rec["time"]["base"] == "log" and rec["time"]["log_minus_header_ms"] == {"camera": 50.0, "lidar": -4750.0}
    assert rec["time"]["log_minus_last_point_ms"] == -4950.0
    assert (rec["time"]["window_ms"], rec["time"]["scan_period_ms"]) == (100.0, 500.0)  # at most 100 ms
    # The gap is named by the last points: the header stamps also hold the 200 ms sweep.
    assert rec["warnings"] == ["the camera's and the LiDAR's header clocks differ by +5.00 s (log time minus header "
                               "stamp: camera 0.050 s, LiDAR -4.750 s; log time minus each scan's last point: LiDAR "
                               "-4.950 s), so frames and scans are matched by log time, which is less exact; give "
                               "time_offset_s in the calibration (0 when both use one clock)"]
    upload(J, {"T_cam_lidar": T_CAM_LIDAR.tolist(), "time_offset_s": 5.0})
    rec = scaled(J)
    assert rec["ok"] and rec["s"] == pytest.approx(1.25, rel=0.01) and rec["warnings"] == []
    assert rec["time"]["base"] == "header" and rec["time"]["offset_ms"] == 5000.0

    # A wrong offset still takes the header base, but the log times disagree with it: a warning, and no
    # frame finds its points.
    upload(J, {"T_cam_lidar": T_CAM_LIDAR.tolist(), "time_offset_s": 4.0})
    assert failed(J).startswith("LiDAR points cover the object in only 0 of 8 views")
    rec = json.loads((J / "pool" / "lidar.json").read_text())
    assert rec["time"]["base"] == "header" and rec["warnings"][0] == (
        "time_offset_s is 4 s, but the log times put the LiDAR's header clock +5.00 s from the camera's (log time "
        "minus header stamp: camera 0.050 s, LiDAR -4.750 s; log time minus each scan's last point: LiDAR -4.950 s); "
        "check time_offset_s")

    # The camera's header stamps cannot be used: the log base, where the offset is not added (log times
    # come from the recorder's one clock), so every frame still finds its own scan.
    upload(J, {"T_cam_lidar": T_CAM_LIDAR.tolist(), "time_offset_s": 5.0})
    st = json.loads((J / "frames" / "stamps.json").read_text())
    (J / "frames" / "stamps.json").write_text(json.dumps({**st, "clock": "log"}))
    rec = scaled(J)
    assert rec["ok"] and rec["s"] == pytest.approx(1.25, rel=0.01), rec["reason"]
    assert (rec["time"]["base"], rec["time"]["offset_ms"]) == ("log", 0.0)
    assert rec["warnings"] == ["the camera's header stamps are zero, go backwards or repeat, so frames and scans are "
                               "matched by log time",
                               "time_offset_s (5 s) is not used: it relates the header stamps, and frames and scans "
                               "are matched by log time"]

    # A merged bag: each sensor's log times copy its own header stamps (plus the same delay), so the
    # LiDAR's scans are logged 5 s after the frames. The offset finds them; the header stamps agree with
    # it, though a scan is logged 150 ms before its last point. A live bag on one clock with a wrong
    # offset has the same log times, so a warning names both readings.
    merged = write_scene_bag(tmp_path / "merged.bag", n=8, kind="livox", lidar_clock_s=5.0, restamped=True, step=2)
    J = make_job(tmp_path / "m", merged, lidar_topic=LIVOX)
    upload(J, {"T_cam_lidar": T_CAM_LIDAR.tolist(), "time_offset_s": 5.0})
    rec = scaled(J)
    assert rec["ok"] and rec["s"] == pytest.approx(1.25, rel=0.01), rec["reason"]
    assert rec["warnings"] == [
        "time_offset_s is 5 s, but the log times put the LiDAR's header clock within 0.2 s of the camera's (log time "
        "minus header stamp: camera 0.050 s, LiDAR 0.050 s; log time minus each scan's last point: LiDAR -0.150 s); "
        "either the bag's log times copy the header stamps, or time_offset_s is wrong (0 when both use one clock); "
        "check time_offset_s"]
    assert rec["time"]["base"] == "header" and rec["time"]["log_minus_header_ms"] == {"camera": 50.0, "lidar": 50.0}
    assert rec["time"]["log_minus_last_point_ms"] == -150.0
    # The same without the LiDAR's own clock: the header base by the header stamps, with no offset given.
    restamped = write_scene_bag(tmp_path / "restamped.bag", n=8, kind="livox", restamped=True, step=2)
    rec = scaled(make_job(tmp_path / "r", restamped, lidar_topic=LIVOX))
    assert rec["ok"] and rec["s"] == pytest.approx(1.25, rel=0.01) and rec["warnings"] == [], rec["reason"]
    assert rec["time"]["base"] == "header"


def test_a_slow_lidar_link(tmp_path):
    """One clock, but the LiDAR's scans reach the recorder late. 180 ms after they are swept: the clocks
    still agree, so the header base, and the read span of +-0.4 s still holds each frame's scan, which is
    logged 380 ms after the frame (+-0.3 s would miss it). 220 ms: the log times put the clocks apart,
    so the log base, where every point comes 220 ms late and no frame finds its points; time_offset_s 0
    says that the clocks are one, and the header base finds them."""
    slow = write_scene_bag(tmp_path / "slow.bag", n=8, kind="livox", lidar_late_s=0.18, step=2)
    rec = scaled(make_job(tmp_path / "a", slow, lidar_topic=LIVOX))
    assert rec["ok"] and rec["s"] == pytest.approx(1.25, rel=0.01) and rec["warnings"] == [], rec["reason"]
    assert rec["time"]["base"] == "header" and rec["time"]["log_minus_last_point_ms"] == 230.0
    slower = write_scene_bag(tmp_path / "slower.bag", n=8, kind="livox", lidar_late_s=0.22, step=2)
    J = make_job(tmp_path / "b", slower, lidar_topic=LIVOX)
    assert failed(J).startswith("LiDAR points cover the object in only 0 of 8 views")
    rec = json.loads((J / "pool" / "lidar.json").read_text())
    assert rec["time"]["base"] == "log" and rec["warnings"][0].startswith(
        "the camera's and the LiDAR's header clocks differ by -0.22 s")
    upload(J, {"T_cam_lidar": T_CAM_LIDAR.tolist(), "time_offset_s": 0})
    rec = scaled(J)
    assert rec["ok"] and rec["s"] == pytest.approx(1.25, rel=0.01), rec["reason"]
    assert (rec["time"]["base"], rec["time"]["offset_ms"]) == ("header", 0.0) and rec["warnings"] == [
        "time_offset_s is 0 s, but the log times put the LiDAR's header clock -0.22 s from the camera's (log time "
        "minus header stamp: camera 0.050 s, LiDAR 0.470 s; log time minus each scan's last point: LiDAR 0.270 s); "
        "check time_offset_s"]


def sweep_job(root, period, phase, late, rate_hz=None):
    """A job of one camera frame (stamped S0 + 3 s, logged LAG later) and a Livox topic that sweeps for one
    period (ns), from phase ns after each multiple of the period, and is logged late ns after its last
    point. Every point lies 2 m ahead of the camera, and its x in the camera's frame is its time after the
    frame in s, so the frame's camera points tell which times it got. rate_hz replaces the listing's rate.
    (J, job.json)."""
    H = S0 + 3 * 10**9

    def make(m):
        P = np.hstack([F.intrinsics(*SIZE), np.zeros((3, 1))])
        links = [("base_link", CAM, *T_BASE_CAM), ("base_link", LIDAR, *T_BASE_LIDAR)]
        out = [("/cam/camera_info", CI, S0, m.info(S0, [0.0] * 5, F.intrinsics(*SIZE), P, size=SIZE)),
               ("/tf_static", TFM, S0, m.tf(S0, links)),
               (CAMERA, IMG, H + LAG, m.image(H, picture(0, SIZE), "rgb8", frame=CAM))]
        for k in range(int(6e9 // period)):
            first = S0 + k * period + phase
            offs = np.linspace(0, period - 1_000_000, 200).astype(np.int64)
            X = np.c_[(first + offs - H) / 1e9, np.zeros(200), np.full(200, 2.0), np.ones(200)]
            X = (X @ np.linalg.inv(T_CAM_LIDAR).T)[:, :3]
            pts = [(int(o), *x, 0x10) for o, x in zip(offs, X)]
            out.append((LIVOX, m.livox, first + int(offs[-1]) + late, m.livox_msg(first, first, pts, frame=LIDAR)))
        return sorted(out, key=lambda x: x[2])

    bag = write_bag(root / "sweeps.bag", make=make)
    J = root / "job"
    (J / "frames").mkdir(parents=True)
    found = rosbag.image_topics(bag)
    if rate_hz is not None:
        found["lidar"][0]["rate_hz"] = rate_hz
    (J / "frames" / "topics.json").write_text(json.dumps(found))
    st = {}
    clock = rosbag.probe(bag, CAMERA, stamps_out=st)["clock"]
    (J / "frames" / "stamps.json").write_text(json.dumps({"topic": CAMERA, "clock": clock, **st}))
    (J / "scene" / "images").mkdir(parents=True)
    Image.fromarray(picture(0, SIZE)).save(J / "scene" / "images" / "f00000.png")
    job = {"video": {"name": bag.name, "path": str(bag)}, "source": {"kind": "rosbag", "topic": CAMERA},
           "lidar": {"kind": "rosbag", "topic": LIVOX}, "calibration": None}
    return J, job


@pytest.mark.parametrize("period, phase, late, rate_hz, reads", [
    (200_000_000, 40_000_000, LAG + 190_000_000, None, 1),  # 5 Hz, 0.19 s later than the camera
    (400_000_000, 250_000_000, LAG, None, 1),  # 2.5 Hz, as late as the camera
    (200_000_000, 40_000_000, LAG + 190_000_000, 20.0, 2)])  # the listing's rate is wrong: a second read
def test_a_slow_lidar_sweep_after_the_frame(tmp_path, monkeypatch, period, phase, late, rate_hz, reads):
    """A sweep that starts inside the frame's window, after the frame's stamp, is logged one sweep later,
    plus the LiDAR's delay, which the clock check accepts up to 0.2 s more than the camera's. The stage
    reads that far from the frame (read_span: the window, a scan period and the clock tolerance), so the
    frame gets the points of its whole window (+-100 ms). Before, it read +-0.4 s only, and the points
    after the frame were lost without a warning. The period comes from the listing's rate, and when the
    scans read show a longer one, the stage reads the rest too."""
    J, job = sweep_job(tmp_path, period, phase, late, rate_hz)
    calls = []
    scans = rosbag.scans
    monkeypatch.setattr(rosbag, "scans", lambda *a: calls.append(a) or scans(*a))
    samples, info, clouds = L.rosbag_samples(J, job, {"kind": "rosbag", "topic": LIVOX}, ["f00000"])
    assert (info["time"]["base"], info["time"]["window_ms"], info["warnings"]) == ("header", 100.0, [])
    assert info["time"]["scan_period_ms"] == period / 1e6 and len(calls) == reads
    t = clouds["f00000"][0][:, 0]  # the camera points' x: each point's time after the frame, in s
    assert len(samples["f00000"]) == len(t) and t.min() == pytest.approx(-0.1, abs=0.003)
    assert t.max() == pytest.approx(0.1, abs=0.003)
    assert L.read_span(1e8) == 4e8 and L.read_span(2e8) == 5e8 and L.read_span(5e8) == 8e8
    assert L.read_span(5e9) == 8e8  # a listing's rate of 0.2 Hz reads no longer than 2 Hz does


def test_one_frame_for_the_camera_and_the_lidar(tmp_path, monkeypatch):
    """The camera and the LiDAR share one frame_id, and the bag has no TF: the link is the identity, as the
    listing says, and the axes come from the frame's name. Before, the stage said that TF does not link the
    frame to itself."""
    monkeypatch.setattr(sys.modules[__name__], "LIDAR", CAM)  # the scans' frame_id
    monkeypatch.setattr(sys.modules[__name__], "cam_lidar", lambda i=0, turn=0.0: np.eye(4))  # their points
    bag = write_scene_bag(tmp_path / "one.bag", n=6, tf=None)
    J = make_job(tmp_path, bag)
    found = json.loads((J / "frames" / "topics.json").read_text())
    assert (found["lidar"][0]["frame_id"], found["topics"][0]["tf_links"], found["tf"]) == (CAM, {POINTS: "static"}, [])
    assert jobs.lidar_settings(J, json.loads((J / "job.json").read_text()), {"topic": POINTS})["topic"] == POINTS
    rec = scaled(J)
    assert rec["ok"] and rec["s"] == pytest.approx(1 / F.FAKE_DA3_SCALE, rel=0.01), rec["reason"]
    ext = rec["extrinsic"]
    assert (ext["source"], ext["chain"], ext["link"], ext["camera_axes"], ext["camera_axes_from"]) == (
        "tf", [CAM], "static", "optical", "name")
    assert np.allclose(ext["T_cam_lidar"], np.eye(4)) and rec["warnings"] == []



def test_one_frame_takes_its_axes_from_all_of_tf(monkeypatch):
    """One frame, named cam0, for the camera and the LiDAR, and no TF of it near the frames (only an unrelated
    static link): the link is the identity, and the stage decides the camera's axes from all of /tf, as the
    listing does, so a body-to-optical link logged away from the frames counts. Before, it decided them from
    the edges near the frames, so by the name only."""
    calls, imu = [], ("base_link", "imu", np.eye(4), True, 0)

    def transforms(r, windows=None):
        calls.append(windows is None)
        return [imu] if windows is not None else [imu, ("base_link", "cam0", matrix(*T_BASE_CAM), False, 10**10)]

    monkeypatch.setattr(rosbag, "open_bag", lambda path: contextlib.nullcontext(None))
    monkeypatch.setattr(rosbag, "transforms", transforms)
    ext, per = L.extrinsic("one.bag", "cam0", "cam0", POINTS, None, None, None, {"f00000": [(0, 1)]}, {"f00000": 0}, [])
    assert (ext["chain"], ext["link"], ext["camera_axes"], ext["camera_axes_from"]) == (["cam0"], "static", "optical", "tf")
    assert np.allclose(per["f00000"], np.eye(4)) and calls == [False, True]

def test_a_bad_point_time_does_not_move_its_scan(monkeypatch):
    """A scan's last point (read_scans' end_ns) is its latest time, unless that time lies far past the rest:
    point_times keeps any time within 0.5 s of the stamp, and in the log base the last point moves every
    point of the scan. A 10 Hz scan with one time at 450 ms keeps its last point at 98 ms."""
    t = S0 + np.arange(0, 100_000_000, 1_000_000)
    bad = t.copy()
    bad[-1] = S0 + 450_000_000
    early = t.copy()
    early[0] = S0 - 450_000_000  # one bad time before the sweep leaves the last point as it is
    few = S0 + np.array([0, 90_000_000])  # a scan of two points keeps its latest time
    xyz = np.arange(300.0).reshape(100, 3)

    def fake_scans(path, topic, windows):
        for k, times in enumerate((t, bad, early, few)):
            yield S0 + k * 10**9, S0, xyz[:len(times)], times

    monkeypatch.setattr(rosbag, "scans", fake_scans)
    got = L.read_scans("x.bag", POINTS, [(S0, S0 + 10**10)])
    assert [s[5] - S0 for s in got] == [99_000_000, 98_000_000, 99_000_000, 90_000_000]
    # In the log base the scan is logged 20 ms after its last point. A frame logged with it gets the points
    # swept 48 to 98 ms after the stamp, and a frame logged 50 ms earlier gets every point but the bad one.
    scan = [(S0 + 118_000_000, S0, xyz, bad, None, got[1][5])]
    assert len(L.frame_points(scan, "log", S0 + 118_000_000, 1e8)) == 51
    assert len(L.frame_points(scan, "log", S0 + 68_000_000, 1e8)) == 99  # all but the bad time


def test_time_base_and_matching_rules(monkeypatch):
    stamps = {"clock": "header", "header_ns": [S0, S0 + 10**8], "log_ns": [S0 + LAG, S0 + 10**8 + LAG]}
    frames = ["f00000", "f00001"]

    def scans(lag, head=0, end=None):
        """Two scans 100 ms apart (read_scans' tuples), logged lag after their stamps; end: the time of each
        one's last point after its stamp (None: no per-point times)."""
        out = []
        for k in range(2):
            h = S0 + k * 10**8 + head
            t = None if end is None else np.array([h + end])
            out.append((S0 + k * 10**8 + lag, h, np.zeros((1, 3)), t, None, None if end is None else h + end))
        return out

    # Without per-point times the clocks agree when the LiDAR's log-minus-header offset is within 0.2 s of the
    # camera's. A 10 Hz scan stamped at its sweep's start is logged 100 ms later, and a LiDAR clock 250 ms
    # behind looks like a 250 ms sweep: the log base, which takes such a scan at the middle of its sweep.
    assert L.time_base(stamps, frames, scans(LAG + 150_000_000), None)[0] == "header"
    base, rec, warn = L.time_base(stamps, frames, scans(LAG + 250_000_000), None)
    assert base == "log" and "differ by -0.25 s" in warn[0] and (rec["log_minus_header_ms"],
                                                                rec["log_minus_last_point_ms"]) == (
        {"camera": 50.0, "lidar": 300.0}, None)
    base, _, warn = L.time_base(stamps, frames, scans(LAG - 250_000_000), None)
    assert base == "log" and "differ by +0.25 s" in warn[0]
    # With them, also after its last point: a live recorder logs a scan once it is swept. A 5 Hz scan stamped
    # at its start and logged 60 ms after its last point (260 ms after its stamp) is on the camera's clock.
    base, rec, warn = L.time_base(stamps, frames, scans(LAG + 210_000_000, end=200_000_000), None)
    assert (base, warn, rec["log_minus_header_ms"], rec["log_minus_last_point_ms"]) == (
        "header", [], {"camera": 50.0, "lidar": 260.0}, 60.0)
    # A bag whose log times copy the header stamps: a 4 Hz scan is logged 200 ms before its last point, and its
    # header stamp agrees with the camera's.
    base, rec, warn = L.time_base(stamps, frames, scans(LAG, end=250_000_000), None)
    assert (base, warn, rec["log_minus_header_ms"], rec["log_minus_last_point_ms"]) == (
        "header", [], {"camera": 50.0, "lidar": 50.0}, -200.0)
    # Neither agrees: the warning names the gap by the last points.
    base, _, warn = L.time_base(stamps, frames, scans(LAG + 350_000_000, end=100_000_000), None)
    assert base == "log" and warn == [
        "the camera's and the LiDAR's header clocks differ by -0.25 s (log time minus header stamp: camera 0.050 s, "
        "LiDAR 0.400 s; log time minus each scan's last point: LiDAR 0.300 s), so frames and scans are matched by log "
        "time, which is less exact; give time_offset_s in the calibration (0 when both use one clock)"]
    base, rec, warn = L.time_base(stamps, frames, scans(LAG, head=2 * 10**9), 2 * 10**9)  # the offset explains it
    assert (base, rec["offset_ms"], warn) == ("header", 2000.0, [])
    # With an offset the base is the header's; the log times only check it. A bag whose log times copy the
    # header stamps (scans logged 2 s later too) agrees with it; log times that fit neither give a warning.
    # The log times of such a bag are those of a live bag on one clock with a wrong offset, so when only the
    # zero shift fits, a warning names both readings.
    both = ("time_offset_s is 2 s, but the log times put the LiDAR's header clock within 0.2 s of the camera's (log "
            "time minus header stamp: camera 0.050 s, LiDAR 0.050 s); either the bag's log times copy the header "
            "stamps, or time_offset_s is wrong (0 when both use one clock); check time_offset_s")
    assert L.time_base(stamps, frames, scans(LAG + 2 * 10**9, head=2 * 10**9), 2 * 10**9)[1:] == (
        {"base": "header", "offset_ms": 2000.0, "log_minus_header_ms": {"camera": 50.0, "lidar": 50.0},
         "log_minus_last_point_ms": None},
        [both])
    assert L.time_base(stamps, frames, scans(LAG), 2 * 10**9)[1:] == (
        {"base": "header", "offset_ms": 2000.0, "log_minus_header_ms": {"camera": 50.0, "lidar": 50.0},
         "log_minus_last_point_ms": None},
        [both])
    assert L.time_base(stamps, frames, scans(LAG), 10**8)[2] == []  # a small offset fits too
    base, rec, warn = L.time_base(stamps, frames, scans(LAG, head=2 * 10**9), 10**9)
    assert (base, rec["offset_ms"]) == ("header", 1000.0) and warn == [
        "time_offset_s is 1 s, but the log times put the LiDAR's header clock +2.00 s from the camera's (log time "
        "minus header stamp: camera 0.050 s, LiDAR -1.950 s); check time_offset_s"]
    # An offset of 0 is given: the header base, where the log times alone would choose the log base.
    base, rec, warn = L.time_base(stamps, frames, scans(LAG + 350_000_000), 0)
    assert (base, rec["offset_ms"]) == ("header", 0.0) and warn == [
        "time_offset_s is 0 s, but the log times put the LiDAR's header clock -0.35 s from the camera's (log time "
        "minus header stamp: camera 0.050 s, LiDAR 0.400 s); check time_offset_s"]
    assert L.time_base(stamps, frames, scans(LAG + 150_000_000), 0)[1:] == (
        {"base": "header", "offset_ms": 0.0, "log_minus_header_ms": {"camera": 50.0, "lidar": 200.0},
         "log_minus_last_point_ms": None}, [])
    no_head = [(S0 + LAG, 0, np.zeros((1, 3)), None, None, None)] + scans(LAG)[1:]
    base, _, warn = L.time_base(stamps, frames, no_head, None)
    assert base == "log" and warn == ["some scans have no header stamp, so frames and scans are matched by log time"]
    base, rec, warn = L.time_base({**stamps, "clock": "log"}, frames, scans(LAG), None)
    assert base == "log" and rec["log_minus_header_ms"]["camera"] is None and "camera's header stamps" in warn[0]
    base, rec, warn = L.time_base({**stamps, "clock": "log"}, frames, scans(LAG), 10**9)  # not used in the log base
    assert (base, rec["offset_ms"], len(warn)) == ("log", 0.0, 2) and warn[1] == (
        "time_offset_s (1 s) is not used: it relates the header stamps, and frames and scans are matched by log time")

    # The scan period: the median step between the scans read (steps between read windows do not count),
    # else topics.json's rate, else 100 ms.
    def at(*ms):
        return [(S0 + t * 10**6, S0 + t * 10**6 - 7, np.zeros((1, 3)), None, None, None) for t in ms]

    assert L.scan_period(at(0, 100, 200, 300, 5000, 5100, 5200), "header", 1000.0) == (1e8, "scans")
    assert L.scan_period(at(0, 5000), "log", 20.0) == (5e7, "rate_hz")
    assert L.scan_period(at(0), "header", None) == (1e8, "default")
    # The window: half the period, from 50 to 100 ms.
    assert [L.window(p) for p in (5e7, 1e8, 1.6e8, 2e8, 5e8)] == [5e7, 5e7, 8e7, 1e8, 1e8]

    # Per-point times: the points within the window, in the header's or the log's clock.
    t = S0 + np.arange(0, 100_000_000, 10_000_000)
    xyz = np.arange(30.0).reshape(10, 3)
    scan = [(S0 + 120_000_000, S0, xyz, t, None, int(t.max()))]
    assert len(L.frame_points(scan, "header", S0 + 50_000_000, 1e8)) == 10
    assert L.frame_points(scan, "header", S0 + 120_000_000, 1e8).tolist() == xyz[7:].tolist()  # 70 to 90 ms
    # A 5 Hz LiDAR's window is +-100 ms: from 150 ms it reaches back to the points at 50 to 90 ms.
    assert len(L.frame_points(scan, "header", S0 + 150_000_000, 1e8)) == 0
    assert L.frame_points(scan, "header", S0 + 150_000_000, 2e8).tolist() == xyz[5:].tolist()
    # The log base puts the last point (90 ms) at the log time (120 ms), so every point 30 ms later. The
    # stamp (0 ms) at the log time would put them 120 ms later, a whole sweep after they were measured.
    assert L.frame_points(scan, "log", S0 + 150_000_000, 1e8).tolist() == xyz[7:].tolist()
    assert len(L.frame_points(scan, "log", S0 + 240_000_000, 1e8)) == 0
    # The last point is the whole scan's (read_scans takes it before in_view): a 360 degree LiDAR that sweeps
    # the camera's view first keeps only its points from 0 to 90 ms, but its sweep ends at 199 ms and it is
    # logged at 250 ms, so they come at 51 to 141 ms. The last point kept (90 ms) would put them at 160 to 250.
    swept = [(S0 + 250_000_000, S0, xyz, t, None, S0 + 199_000_000)]
    assert L.frame_points(swept, "log", S0 + 100_000_000, 1e8).tolist() == xyz.tolist()
    # Without them: the nearest scan, within one scan period; in the log base by the middle of its sweep,
    # half a period before its log time.
    plain = [(S0 + k * 10**8, S0 + k * 10**8, xyz + k, None, None, None) for k in range(3)]
    assert L.frame_points(plain, "header", S0 + 290_000_000, 1e8).tolist() == (xyz + 2).tolist()
    assert len(L.frame_points(plain, "header", S0 + 310_000_000, 1e8)) == 0
    assert L.frame_points(plain, "header", S0 + 40_000_000, 1e8).tolist() == xyz.tolist()
    assert L.frame_points(plain, "log", S0 + 40_000_000, 1e8).tolist() == (xyz + 1).tolist()
    assert L.frame_points(plain, "log", S0 - 40_000_000, 1e8).tolist() == xyz.tolist()

    # While reading, a scan keeps only the points that keep chooses (with their times); a scan that keeps
    # none still counts for the clocks, and the window skips it. Its last point's time is of all its points.
    def fake_scans(path, topic, windows):
        yield S0 + LAG, S0, np.array([[0, 0, 2.0], [0, 0, -2.0]], np.float32), np.array([S0, S0 + 1])
        yield S0 + LAG + 10**8, S0 + 10**8, np.array([[0, 0, -1.0]], np.float32), np.array([S0 + 10**8])

    monkeypatch.setattr(rosbag, "scans", fake_scans)
    got = L.read_scans("x.bag", POINTS, [(S0, S0 + 10**9)], keep=lambda xyz, log: xyz[:, 2] > 0)
    assert [(log, head, xyz.tolist(), t.tolist(), part, end) for log, head, xyz, t, part, end in got] == [
        (S0 + LAG, S0, [[0, 0, 2.0]], [S0], None, S0 + 1),
        (S0 + LAG + 10**8, S0 + 10**8, [], [], None, S0 + 10**8)]
    assert L.frame_points(got, "header", S0, 1e8).tolist() == [[0, 0, 2.0]]
    assert L.frame_points(got, "log", S0 + LAG + 10**8, 1e8).shape == (0, 3)
    assert L.frame_points([], "header", S0, 1e8).shape == (0, 3)  # a frame whose windows hold no scan
    # whole: a random subset of each scan, taken before keep, with the points' times.
    got = L.read_scans("x.bag", POINTS, [(S0, S0 + 10**9)], keep=lambda xyz, log: xyz[:, 2] > 0, whole=1)
    (xyz, t), (xyz2, t2) = (s[4] for s in got)
    assert (xyz.tolist(), t.tolist()) in (([[0, 0, 2.0]], [S0]), ([[0, 0, -2.0]], [S0 + 1]))
    assert (xyz2.tolist(), t2.tolist()) == ([[0, 0, -1.0]], [S0 + 10**8])
    assert L.frame_points([(s[0], s[1], *s[4], s[5]) for s in got], "header", S0 + 10**8, 1e8).tolist() == [
        [0, 0, -1.0]]
    pick = L.at_most(np.arange(10), 3, 7).tolist()  # fixed by the seed, in order
    assert pick == L.at_most(np.arange(10), 3, 7).tolist() == sorted(pick) and len(set(pick)) == 3
    assert L.at_most(np.arange(3), 5, 0).tolist() == [0, 1, 2]

    # in_view: a scan keeps the points in the image of a frame whose read window holds its log time, with
    # that frame's transform (f00001's puts the point behind the camera).
    intr = {"source": "test", "K": F.intrinsics(*SIZE), "D": [], "model": None, "R": None, "size": list(SIZE)}
    back = np.diag([1.0, 1.0, -1.0, 1.0])
    keep = L.in_view(["f00000", "f00001"], {"f00000": [(0, 10)], "f00001": [(5, 30)]},
                     {"f00000": np.eye(4), "f00001": back}, intr, {"f00000": SIZE, "f00001": SIZE})
    ahead = np.array([[0.0, 0.0, 2.0], [5.0, 0.0, 1.0]])  # on the axis, and far left of the image
    assert keep(ahead, 2).tolist() == [True, False] and keep(ahead, 7).tolist() == [True, False]
    assert keep(ahead, 20).tolist() == [False, False] and keep(ahead, 40).tolist() == [False, False]
    assert keep(-ahead, 20).tolist() == [True, False]


def test_the_samples_cache(points_bag, tmp_path, monkeypatch):
    """Every extracted frame is sampled, also one that prep left out, so a rerun with the same key reads
    no scans, also after a mask change brings that view into the pool or takes one out; another bag
    file (mtime) or another calibration is a miss."""
    J = make_job(tmp_path, points_bag, frames=[1, 3, 5, 7, 9])
    out = tmp_path / "out"
    for d in ("input/images", "input/object", "masks"):  # prep left f00009 out (its mask was missing)
        (out / d).mkdir(parents=True)
        (J / "pool" / d / "f00009.png").rename(out / d / "f00009.png")
    first = scaled(J)
    assert first["source"]["cache"] == "miss" and len(first["views"]) == 4
    clouds = cloud_files(J)
    assert sorted(clouds) == ["f00001.glb", "f00003.glb", "f00005.glb", "f00007.glb"]
    meta = json.loads((J / "lidar" / "samples.json").read_text())
    frames = ["f00001", "f00003", "f00005", "f00007", "f00009"]
    assert meta["clouds"] == frames  # every frame sampled, also the one that prep left out
    with np.load(J / "lidar" / "clouds.npz") as f:
        assert sorted(f.files) == sorted(f"{n}_{k}" for n in frames for k in ("xyz", "scan"))
        assert all(len(f[f"{n}_xyz"]) == meta["points"][n] for n in frames)
    assert meta["key"] == {"version": 8, "kind": "rosbag",
                           "input": {"name": "points.bag", "bytes": points_bag.stat().st_size,
                                     "mtime_ns": points_bag.stat().st_mtime_ns},
                           "topics": {"camera": CAMERA, "lidar": POINTS}, "calibration_sha256": None,
                           "window_ms": [50.0, 100.0]}
    assert meta["frames"] == frames
    reads = []
    scans = rosbag.scans
    monkeypatch.setattr(rosbag, "scans", lambda *a: reads.append(a) or scans(*a))
    again = scaled(J)
    assert again["source"]["cache"] == "hit" and reads == [] and again["s"] == first["s"]
    same = ("extrinsic", "intrinsics", "time")
    assert {k: again[k] for k in same} == {k: first[k] for k in same}
    assert cloud_files(J) == clouds  # the same bytes from the cache
    for d in ("input/images", "input/object", "masks"):  # a mask change: prep now has f00009
        (out / d / "f00009.png").rename(J / "pool" / d / "f00009.png")
    more = scaled(J)
    assert more["source"]["cache"] == "hit" and reads == [] and len(more["views"]) == 5
    assert more["views"][-1]["name"] == "f00009" and more["views"][-1]["status"] == "used"
    now = cloud_files(J)
    assert sorted(now) == sorted([*clouds, "f00009.glb"])  # its cloud from the cache
    for f, data in clouds.items():  # the same points; only the comparison follows the job's new s
        a, b = read_glb(data), read_glb(now[f])
        assert np.array_equal(a["scan"], b["scan"]) and np.array_equal(a["used"], b["used"])
    assert len(read_glb(J / "lidar" / "cloud" / "f00009.glb")["used"]) == more["views"][-1]["points_used"]
    for d in ("input/images", "input/object", "masks"):  # and another: prep left f00009 out again
        (J / "pool" / d / "f00009.png").unlink()
    fewer = scaled(J)
    assert fewer["source"]["cache"] == "hit" and reads == [] and len(fewer["views"]) == 4
    assert sorted(p.stem for p in (J / "lidar" / "check").glob("*.jpg")) == ["f00001", "f00003", "f00005", "f00007"]
    assert cloud_files(J) == clouds
    (J / "lidar" / "clouds.npz").unlink()  # a cache without its clouds is a miss
    assert scaled(J)["source"]["cache"] == "miss" and len(reads) == 1 and cloud_files(J) == clouds
    os.utime(points_bag, ns=(points_bag.stat().st_atime_ns, points_bag.stat().st_mtime_ns + 10**9))
    assert scaled(J)["source"]["cache"] == "miss" and len(reads) == 2
    upload(J, {"T_cam_lidar": T_CAM_LIDAR.tolist()})
    assert scaled(J)["source"]["cache"] == "miss" and len(reads) == 3
    assert scaled(J)["source"]["cache"] == "hit" and len(reads) == 3


def test_each_failure_says_why(points_bag, tmp_path):
    J = make_job(tmp_path, points_bag, frames=[0, 2, 4, 6, 8])
    job = json.loads((J / "job.json").read_text())
    root = tmp_path / "bags"
    root.mkdir()

    # No TF link and no calibration; the calibration then fixes it.
    set_job(J, video={**job["video"], "path": str(write_scene_bag(root / "no_tf.bag", tf=None))})
    (J / "lidar" / "cloud").mkdir(parents=True)  # an earlier run's points go too
    assert failed(J) == "the bag's TF does not link camera_optical_frame to lidar; upload the calibration"
    assert not (J / "lidar" / "cloud").exists()
    assert json.loads((J / "pool" / "lidar.json").read_text())["source"]["topic"] == POINTS
    upload(J, {"T_cam_lidar": T_CAM_LIDAR.tolist()})
    assert scaled(J)["ok"]
    # A calibration uploaded for another LiDAR topic fails here too, not only at the start (a retry skips that check).
    cal = json.loads((J / "job.json").read_text())["calibration"]
    set_job(J, calibration={**cal, "lidar_topic": LIVOX})
    assert failed(J) == (f"the calibration calib.json is for {LIVOX}, not {POINTS}; choose {LIVOX}, or upload a "
                         f"calibration for {POINTS}")
    set_job(J, calibration={**cal, "lidar_topic": POINTS})
    assert scaled(J)["ok"]
    set_job(J, calibration=None)

    # No camera_info, then a calibration with K; K for another aspect ratio fails.
    set_job(J, video={**job["video"], "path": str(write_scene_bag(root / "no_info.bag", info=False))})
    assert failed(J) == "/cam/image_rect has no usable camera_info (/cam/camera_info); give K (and D) in the calibration"
    upload(J, {"T_cam_lidar": T_CAM_LIDAR.tolist(), "K": F.intrinsics(*SIZE).tolist()})
    assert scaled(J)["intrinsics"]["source"] == "calibration calib.json: K"
    upload(J, {"T_cam_lidar": T_CAM_LIDAR.tolist(), "K": F.intrinsics(*SIZE).tolist(), "image_size": [100, 100]})
    assert failed(J) == ("the intrinsics (calibration calib.json: K) are for 100x100 images but the frames are 96x64; "
                         "give K for the frames' size in the calibration")
    upload(J, {"T_cam_lidar": T_CAM_LIDAR.tolist(), "K": F.intrinsics(192, 128).tolist(), "image_size": [192, 128]})
    assert scaled(J)["ok"]  # K for twice the size, scaled to the frames
    (J / "lidar" / "calibration" / "calib.json").unlink()
    assert failed(J) == "the calibration file calib.json is missing; upload it again"
    set_job(J, calibration=None)

    # A raw topic whose camera_info has an unknown distortion model.
    raw = write_scene_bag(root / "raw.bag", topic="/cam/image_raw", model="weird_model")
    stamps = (J / "frames" / "stamps.json").read_text()
    (J / "frames" / "stamps.json").write_text(json.dumps({**json.loads(stamps), "topic": "/cam/image_raw"}))
    set_job(J, video={**job["video"], "path": str(raw)}, source={"kind": "rosbag", "topic": "/cam/image_raw"})
    assert failed(J) == ("/cam/camera_info: unknown distortion model 'weird_model'; use plumb_bob, rational_polynomial or "
                         "equidistant; use a rectified topic or give K and D in the calibration")
    (J / "frames" / "stamps.json").write_text(stamps)
    set_job(J, video=job["video"], source=job["source"])

    # The stamps of frames/stamps.json are for another topic, or the file is gone: the analysis must run again.
    why = "frames/stamps.json is missing or for another topic; choose the camera topic again to analyze the bag again"
    (J / "frames" / "stamps.json").write_text(json.dumps({**json.loads(stamps), "topic": "/cam/image_raw"}))
    assert failed(J) == why
    (J / "frames" / "stamps.json").unlink()
    assert failed(J) == why
    (J / "frames" / "stamps.json").write_text(stamps)

    # The scans were logged long after the frames. The listing's LiDAR scans at 4 Hz, so the stage reads
    # 0.55 s from each frame (read_span).
    set_job(J, video={**job["video"], "path": str(write_scene_bag(root / "late.bag", lidar_late_s=30.0))})
    assert failed(J) == ("/lidar/points has no scans within 0.55 s of the frames' times; was the LiDAR recording "
                         "during the camera's frames?")
    # A bag without the listed topic: rosbag.py's own reason.
    set_job(J, video={**job["video"], "path": str(write_scene_bag(root / "other.bag", kind="livox", step=4))})
    assert failed(J) == "the bag has no topic /lidar/points"
    set_job(J, video=job["video"])

    # Another topic.
    set_job(J, lidar={"kind": "rosbag", "topic": "/nope"})
    assert failed(J) == "/nope is not a LiDAR topic of the bag"
    set_job(J, lidar=job["lidar"])
    topics = (J / "frames" / "topics.json").read_text()
    (J / "frames" / "topics.json").write_text(json.dumps({k: v for k, v in json.loads(topics).items() if k != "lidar"}))
    assert failed(J) == f"{POINTS} is not a LiDAR topic of the bag"
    (J / "frames" / "topics.json").write_text(topics)

    # T_lidar_cam given as T_cam_lidar: the points miss the object; the estimate says so, with check images.
    upload(J, {"T_cam_lidar": np.linalg.inv(T_CAM_LIDAR).tolist()})
    reason = failed(J)
    rec = json.loads((J / "pool" / "lidar.json").read_text())
    assert reason.startswith("LiDAR points cover the object in only") and len(rec["views"]) == 5
    assert rec["extrinsic"]["source"] == "calibration" and len(list((J / "lidar" / "check").glob("*.jpg"))) == 5
    assert len(cloud_files(J)) == 5  # the clouds too, to see where the points went
    with pytest.raises(SystemExit, match="LiDAR points cover the object in only"):
        L.main(["scale", "--job", str(J)])
    upload(J, {"T_cam_lidar": T_CAM_LIDAR.tolist()})
    assert L.main(["scale", "--job", str(J)]) is None and steps.done("lidar", J)

    # A pool view that prep.json does not know: the estimate's reason.
    prep = json.loads((J / "pool" / "prep.json").read_text())
    (J / "pool" / "prep.json").write_text(json.dumps({**prep, "views": prep["views"][1:]}))
    assert failed(J) == f"{prep['views'][0]['name']} is not in {J / 'pool' / 'prep.json'}; rerun prep"
    (J / "pool" / "prep.json").write_text(json.dumps(prep))

    # A job without LiDAR has no such stage.
    set_job(J, lidar=None)
    with pytest.raises(SystemExit, match="this job has no LiDAR"):
        L.scale(J)
    # Stray's LiDAR on a bag job says why.
    set_job(J, lidar={"kind": "stray"})
    assert failed(J) == "LiDAR of kind stray needs a Stray Scanner capture; this job's input is a rosbag"


def test_a_calibration_with_a_rectified_camera_info(tmp_path):
    """A rectified topic's camera_info R turns the points after the calibration's T_cam_lidar, so T must be
    to the unrectified optical frame: the record says so. K in the calibration leaves R out."""
    a = np.radians(2.0)
    R = np.array([[np.cos(a), 0.0, np.sin(a)], [0.0, 1.0, 0.0], [-np.sin(a), 0.0, np.cos(a)]])
    J = make_job(tmp_path, write_scene_bag(tmp_path / "rect.bag", n=6, tf=None, info_r=R, step=2))
    upload(J, {"T_cam_lidar": T_CAM_LIDAR.tolist()})
    with contextlib.suppress(SystemExit):  # 2 degrees off: the scale may or may not pass
        L.scale(J)
    rec = json.loads((J / "pool" / "lidar.json").read_text())
    assert np.allclose(rec["intrinsics"]["R"], R) and rec["warnings"][0] == (
        "the camera_info of /cam/image_rect has a rectification R of 2.00 deg, which turns the points after the "
        "calibration's T_cam_lidar: that must be to the unrectified optical frame (camera_optical_frame); if it was "
        "calibrated on the rectified images, give K in the calibration too")
    upload(J, {"T_cam_lidar": T_CAM_LIDAR.tolist(), "K": F.intrinsics(*SIZE).tolist()})
    rec = scaled(J)
    assert rec["ok"] and rec["s"] == pytest.approx(1.25, rel=0.01) and rec["warnings"] == []
    assert rec["intrinsics"]["R"] is None


def test_tf_reason():
    assert L.tf_reason("cam", "lidar", "/points") == "the bag's TF does not link cam to lidar; upload the calibration"
    assert L.tf_reason("", "lidar", "/points") == ("the camera's images have no frame_id, so the bag's TF cannot link "
                                                   "them to lidar; upload the calibration")
    assert L.tf_reason("cam", "", "/points") == ("the scans of /points have no frame_id, so the bag's TF cannot link "
                                                 "them; upload the calibration")


# ---- a Stray Scanner capture ----

def make_stray_job(root, portrait=0, n=24, **kw):
    """A Stray Scanner job after da3, as the stages leave it: the zip in video/ (write_stray of
    fake_steps' scene; kw go to it), the real analyze and extract (which unpack it in video/stray),
    fake_steps' masks, prep and the fake DA3 (FAKE_DA3_SCALE, since the job has LiDAR)."""
    from test_webapp_stray import write_stray

    from harpor.webapp import video

    J = root / "job"
    (J / "video").mkdir(parents=True)
    zipped = write_stray(root / "src", n=n, portrait=portrait, **kw).rename(J / "video" / "capture.zip")
    (J / "job.json").write_text(json.dumps({
        "id": "20261021-120000-abcdef", "video": {"name": zipped.name, "path": str(zipped)},
        "source": {"kind": "stray", "topic": None}, "lidar": {"kind": "stray"}, "calibration": None, "mode": "auto",
        "prompt": "box", "slug": "box"}))
    video.analyze(J)
    video.extract(J)
    (J / "scene" / "sam3_box").mkdir()
    for p in sorted((J / "scene" / "images").glob("*.png")):
        size = Image.open(p).size
        mask = F.render(*size, F.frame_angle(J, p.stem))[1]
        Image.fromarray(mask.astype(np.uint8) * 255).save(J / "scene" / "sam3_box" / p.name)
    mvsam3d.prep(J / "scene", "sam3_box", J / "pool", 1024)
    F.da3(J)
    return J


def test_a_stray_capture_gives_the_scale_and_its_cache(tmp_path, capsys, monkeypatch):
    """A portrait capture: its depth images, turned upright as the frames were, give the scale that the
    fake DA3 lacks; a rerun reads no depth image, and another zip does."""
    from harpor.webapp import stray

    J = make_stray_job(tmp_path, portrait=1)
    capsys.readouterr()
    names = mvsam3d.view_names(J / "pool")
    extracted = sorted(p.stem for p in (J / "scene" / "images").glob("*.png"))
    assert F.run_scale(J / "pool", names[0]) == F.FAKE_DA3_SCALE
    rec = scaled(J)
    assert rec["ok"] and rec["s"] == pytest.approx(1 / F.FAKE_DA3_SCALE, rel=0.01), rec["reason"]
    assert steps.done("lidar", J) and steps.guard("lidar", J) is None
    assert [v["name"] for v in rec["views"]] == names and all(v["status"] == "used" for v in rec["views"])
    assert not any("passes" in v for v in rec["views"])  # the depth is the color camera's: no rays
    assert rec["source"] == {"kind": "stray", "file": "capture.zip", "depth_size": [256, 192],
                             "frames": len(extracted), "cache": "miss"}
    assert rec["extrinsic"] == {"source": "stray (depth aligned with the color camera)", "calibration_sha256": None}
    assert rec["intrinsics"] == {"source": "stray: depth scaled to the frame size", "depth_size": [256, 192],
                                 "frame_size": [240, 320], "turns": 1, "min_confidence": 2, "z_range_m": [0.1, 5.0],
                                 "K_from": "odometry.csv"}
    assert rec["time"] == {"base": "frame index"} and rec["warnings"] == []
    assert rec["version"] == lidar_scale.VERSIONS["stray"] == 2  # no rays: a Stray job keeps its scale
    out = capsys.readouterr().out
    assert ("LiDAR stray capture.zip, cache miss; extrinsic from stray (depth aligned with the color camera); "
            "intrinsics from stray: depth scaled to the frame size") in out
    assert "time base frame index" in out and f"metric scale {rec['s']:.4f}" in out
    # The samples are the frames' pixels: they land where the upright camera sees that depth.
    with np.load(J / "lidar" / "samples.npz") as f:
        uvz = f[names[2]]
    depth = F.render(240, 320, F.frame_angle(J, names[2]))[0]
    near = uvz[:, 2] < F.FAR - 0.01
    err = np.abs(depth[lidar_scale.pixel(uvz[near, 1]), lidar_scale.pixel(uvz[near, 0])] / uvz[near, 2] - 1)
    assert len(uvz) == 256 * 192 and np.median(err) < 2e-3

    meta = json.loads((J / "lidar" / "samples.json").read_text())
    zipped = J / "video" / "capture.zip"
    assert meta["key"] == {"version": 7, "kind": "stray",
                           "input": {"name": "capture.zip", "bytes": zipped.stat().st_size,
                                     "mtime_ns": zipped.stat().st_mtime_ns},
                           "turns": 1, "frame_sizes": [[240, 320]], "min_confidence": 2, "z_range_m": [0.1, 5.0]}
    assert meta["frames"] == extracted
    reads, depth_points = [], stray.depth_points
    monkeypatch.setattr(stray, "depth_points", lambda *a, **kw: reads.append(a[1]) or depth_points(*a, **kw))
    again = scaled(J)
    assert again["source"]["cache"] == "hit" and reads == [] and again["s"] == rec["s"]
    assert {k: again[k] for k in ("extrinsic", "intrinsics", "time")} == {k: rec[k] for k in ("extrinsic", "intrinsics",
                                                                                              "time")}
    os.utime(zipped, ns=(zipped.stat().st_atime_ns, zipped.stat().st_mtime_ns + 10**9))  # another upload
    assert scaled(J)["source"]["cache"] == "miss" and sorted(reads) == [int(n[1:]) for n in extracted]


def test_clouds_of_a_stray_capture(tmp_path):
    """Each pool view's cloud holds every depth pixel with a depth, also one of confidence 1, which the scale does
    not use; the used points are samples (their pixels by the upright frame's K, and their depth). Without
    intrinsics there are no clouds, a warning says why, and the scale is the same."""
    from scipy.spatial import cKDTree

    J = make_stray_job(tmp_path, portrait=1)
    names = mvsam3d.view_names(J / "pool")
    root = J / "video" / "stray" / "export"
    doubt = root / "confidence" / f"{int(names[1][1:]):06d}.png"
    conf = np.array(Image.open(doubt))
    conf[100, 50] = 1
    Image.fromarray(conf).save(doubt)
    rec = scaled(J)
    assert rec["ok"] and rec["intrinsics"]["K_from"] == "odometry.csv" and rec["warnings"] == []
    assert sorted(p.stem for p in (J / "lidar" / "cloud").glob("*.glb")) == names
    with np.load(J / "lidar" / "samples.npz") as f:
        samples = {n: f[n] for n in names}
    assert len(samples[names[1]]) == 256 * 192 - 1
    K = F.intrinsics(240, 320)  # the upright frame's
    for v in rec["views"]:
        c = read_glb(J / "lidar" / "cloud" / f"{v['name']}.glb")
        used = opencv(c["used"])
        assert len(c["scan"]) == 256 * 192 and len(used) == v["points_used"] > 100
        uvz = np.c_[K[0, 0] * used[:, 0] / used[:, 2] + K[0, 2], K[1, 1] * used[:, 1] / used[:, 2] + K[1, 2], used[:, 2]]
        assert cKDTree(samples[v["name"]]).query(uvz)[0].max() < 1e-3, v["name"]
        # Its K stays inside stray_samples, so the comparison has the gaps but not DA3's surface.
        m, extras = read_diff(J / "lidar" / "cloud" / f"{v['name']}.glb")
        assert "da3" not in c and len(c["diff"]) == len(m) >= len(used)
        assert extras["s"] == rec["s"] and extras["used"] == v["points_used"] and abs(extras["median_m"]) < 0.02

    # An export without intrinsics: no odometry columns for them, and a camera_matrix.csv that is not one.
    lines = (root / "odometry.csv").read_text().splitlines()
    (root / "odometry.csv").write_text("\n".join(", ".join(x.split(", ")[:9]) for x in lines) + "\n")
    (root / "camera_matrix.csv").write_text("1,0,0\n0,1,0\n")
    (J / "lidar" / "samples.json").unlink()
    bare = scaled(J)
    assert bare["s"] == rec["s"] and bare["intrinsics"]["K_from"] is None and bare["warnings"] == [L.NO_K]
    assert cloud_files(J) == {}


def test_stray_samples_without_depth_and_each_failure(tmp_path, monkeypatch):
    """Frames without a depth image, or with one but without its confidence image, get no samples, with
    a warning; a missing zip, a frames analysis that is not a capture's, or a bag's LiDAR setting on a
    capture fail with the reason, as does a disk too full to unpack the capture again."""
    from harpor.webapp import stray

    J = make_stray_job(tmp_path, n=24, n_depth=22, without_confidence=range(1, 22, 4))
    job = json.loads((J / "job.json").read_text())
    names = mvsam3d.view_names(J / "pool")
    meta = json.loads((J / "frames" / "meta.json").read_text())
    assert meta["video"]["n_depth"] == 22 and meta["video"]["warnings"] == [
        "2 of the 24 frames have no depth image, so they have no LiDAR samples",
        "6 of the 22 depth images have no confidence image, so those frames have no LiDAR samples"]
    frames = sorted(p.stem for p in (J / "scene" / "images").glob("*.png"))
    late = [n for n in frames if int(n[1:]) >= 22]
    unsure = [n for n in frames if int(n[1:]) < 22 and int(n[1:]) % 4 == 1]
    assert late and unsure  # the last frames are candidates of this capture, and some without confidence
    samples, info, clouds = L.stray_samples(J, job, {"kind": "stray"}, names)
    assert sorted(samples) == frames and sorted(clouds) == [n for n in frames if n not in late + unsure]
    assert all(len(samples[n]) == (0 if n in late + unsure else 256 * 192) for n in frames)
    assert info["warnings"] == [f"frames {', '.join(late)} have no depth image, so they have no samples",
                                f"frames {', '.join(unsure)} have a depth image but no confidence image, so they "
                                "have no samples"]
    rec = scaled(J)
    assert rec["ok"] and rec["s"] == pytest.approx(1.25, rel=0.01)
    empty = sorted(n for n in names if n in late + unsure)
    assert rec["warnings"] == info["warnings"] + [f"no LiDAR samples in {len(empty)} of {len(names)} views: "
                                                  f"{', '.join(empty)}"]
    assert {v["name"]: v["status"] for v in rec["views"] if v["name"] in empty} == dict.fromkeys(empty, "no_samples")

    (J / "lidar").rename(tmp_path / "cache")  # the stage reads the capture again
    zipped = J / "video" / "capture.zip"
    zipped.rename(tmp_path / "capture.zip")
    assert failed(J) == "the uploaded export capture.zip is not on the server; upload it again"
    rec = json.loads((J / "pool" / "lidar.json").read_text())
    assert rec["source"] == {"kind": "stray", "file": "capture.zip"} and rec["views"] == []
    (tmp_path / "capture.zip").rename(zipped)
    (J / "frames" / "meta.json").write_text(json.dumps({**meta, "video": {**meta["video"], "kind": "video"}}))
    assert failed(J) == "frames/meta.json is not of a Stray Scanner capture; analyze the input again"
    (J / "frames" / "meta.json").write_text(json.dumps(meta))
    (J / "video" / "stray" / ".unpacked.json").unlink()  # the stage unpacks the zip again, onto a full disk

    def full(*a):
        raise OSError(28, "No space left on device")

    with monkeypatch.context() as m:
        m.setattr(stray, "_extract", full)
        assert failed(J) == "cannot unpack capture.zip: [Errno 28] No space left on device"
    assert sorted(p.name for p in (J / "video" / "stray").iterdir()) == []
    set_job(J, lidar={"kind": "rosbag", "topic": POINTS})
    assert failed(J) == "LiDAR of kind rosbag needs a rosbag input; this job's input is a Stray Scanner capture"
    set_job(J, lidar={"kind": "stray"})
    assert scaled(J)["ok"]


# ---- the measured returns for the agent's LiDAR geometry (write_geometry) ----

def geometry(J):
    return json.loads((J / "lidar" / "geometry" / "index.json").read_text())


def test_the_measured_returns_of_a_rosbag(points_bag, tmp_path, monkeypatch):
    """Each pool view keeps its measured endpoints row for row with the samples, the LiDAR's origin in the same
    rectified optical frame, its pixels through prep's crop, its acquisition, and flags; the index is in
    pool/lidar.json by sha256. A cache hit keeps them; an interrupted write leaves no index; another calibration
    makes the agent stage report them as stale."""
    from harpor.webapp import agent_step

    J = make_job(tmp_path, points_bag)
    rec = scaled(J)
    index = geometry(J)
    assert rec["geometry"]["sha256"] == hashlib.sha256((J / "lidar" / "geometry" / "index.json").read_bytes()).hexdigest()
    names = mvsam3d.view_names(J / "pool")
    prep = {v["name"]: v["crop"] for v in json.loads((J / "pool" / "prep.json").read_text())["views"]}
    with np.load(J / "lidar" / "samples.npz") as f:
        samples = {n: f[n] for n in names}
    K = F.intrinsics(*SIZE)
    for n in names:
        v = index["views"][n]
        assert (v["status"], v["model"], v["confidence"]) == ("available", "lidar_ray", "not_provided")
        assert v["time"]["scans"] and v["time"]["window_ns"][0] < v["time"]["t_ns"] < v["time"]["window_ns"][1]
        with np.load(J / "lidar" / "geometry" / v["file"]) as g:
            xyz, px, row, flags, origin = g["xyz"], g["pixel"], g["row"], g["flags"], g["origin"]
        assert len(xyz) == len(samples[n]) == len(px) and (row == np.arange(len(xyz))).all()
        assert np.allclose(origin, T_CAM_LIDAR[:3, 3], atol=1e-6) and np.allclose(v["origin"], origin)
        uv = xyz[:, :2] / xyz[:, 2:] * [K[0, 0], K[1, 1]] + K[:2, 2]  # the endpoints project to the samples' pixels
        assert np.allclose(uv, samples[n][:, :2], atol=2e-3) and np.allclose(xyz[:, 2], samples[n][:, 2], rtol=1e-5)
        size = Image.open(J / "pool" / "masks" / f"{n}.png").size
        gu, gv = lidar_scale.source_to_grid(samples[n][:, 0], samples[n][:, 1], prep[n], size)
        assert np.allclose(px, np.c_[gu, gv])
        assert (flags & L.OFFSET).all() and (flags & L.IN_MASK).sum() > 100 and v["counts"]["in_mask"] > 100
        assert v["counts"]["boundary"] > 0 and v["mask_sha256"]
    assert steps.done("lidar", J)
    assert scaled(J)["source"]["cache"] == "hit" and geometry(J)["views"].keys() == index["views"].keys()
    assert all(geometry(J)["views"][n]["time"] == index["views"][n]["time"] for n in names)  # kept on a cache hit
    # An interrupted write: the third NPZ fails, so no index, and the scale is still found.
    real, calls = L.replace, []

    def flaky(path, save, *a, **kw):
        calls.append(path)
        if len(calls) == 3:
            raise OSError("disk full")
        return real(path, save, *a, **kw)

    monkeypatch.setattr(L, "replace", flaky)
    rec = scaled(J)
    assert rec["ok"] and rec["geometry"] is None and "disk full" in rec["warnings"][-1]
    assert not (J / "lidar" / "geometry" / "index.json").exists()
    monkeypatch.setattr(L, "replace", real)
    job = json.loads((J / "job.json").read_text())
    assert "kept no measured returns" in agent_step.geometry_request(J, job, "inspect")["reason"]
    scaled(J)
    upload(J, {"T_cam_lidar": T_CAM_LIDAR.tolist(), "time_offset_s": 0.0})  # another calibration: stale
    job = json.loads((J / "job.json").read_text())
    assert "missing, failed or stale" in agent_step.geometry_request(J, job, "inspect")["reason"]


def test_the_measured_returns_of_a_portrait_stray_capture(tmp_path):
    """The aligned depth camera: origin 0, the upright confidence-filtered points, measured confidence. Without
    intrinsics every view is unavailable with the reason."""
    J = make_stray_job(tmp_path, portrait=1)
    rec = scaled(J)
    index = geometry(J)
    names = mvsam3d.view_names(J / "pool")
    assert rec["geometry"]["views"] == len(names) and index["kind"] == "stray"
    K = F.intrinsics(240, 320)
    with np.load(J / "lidar" / "samples.npz") as f:
        samples = {n: f[n] for n in names}
    for n in names:
        v = index["views"][n]
        assert (v["model"], v["confidence"], v["origin"]) == ("aligned_depth_camera", "measured", [0.0, 0.0, 0.0])
        assert v["time"]["frame"] == int(n[1:])
        with np.load(J / "lidar" / "geometry" / v["file"]) as g:
            xyz, flags = g["xyz"], g["flags"]
        uv = xyz[:, :2] / xyz[:, 2:] * [K[0, 0], K[1, 1]] + K[:2, 2]
        assert len(xyz) == len(samples[n]) and np.allclose(uv, samples[n][:, :2], atol=2e-3)
        assert not (flags & (L.OFFSET | L.CONF_MISSING)).any()
    root = J / "video" / "stray" / "export"
    lines = (root / "odometry.csv").read_text().splitlines()
    (root / "odometry.csv").write_text("\n".join(", ".join(x.split(", ")[:9]) for x in lines) + "\n")
    (root / "camera_matrix.csv").write_text("1,0,0\n0,1,0\n")
    (J / "lidar" / "samples.json").unlink()
    bare = scaled(J)
    assert bare["geometry"]["views"] == 0
    assert all(v["status"] == "unavailable" and "no intrinsics" in v["reason"] for v in geometry(J)["views"].values())


def test_an_older_job_keeps_its_returns_without_a_new_scale(points_bag, tmp_path):
    """lidar geometry on a job whose lidar stage ran before the returns were kept: the index and pool/lidar.json's
    geometry appear, the record's scale stays (also when the estimate would give another), and the stage stays done."""
    J = make_job(tmp_path, points_bag)
    rec = scaled(J)
    shutil_rmtree(J / "lidar" / "geometry")
    old = {k: v for k, v in rec.items() if k != "geometry"}
    old["s"] = rec["s"] * 1.0001  # the run was built with this one
    (J / "pool" / "lidar.json").write_text(json.dumps(old))
    new = L.geometry(J)
    assert new["s"] == old["s"] and new["geometry"]["upgraded"] == {"s_kept": old["s"], "s_now": rec["s"]}
    assert new["geometry"]["sha256"] == hashlib.sha256((J / "lidar" / "geometry" / "index.json").read_bytes()).hexdigest()
    assert steps.done("lidar", J) and json.loads((J / "pool" / "lidar.json").read_text()) == new
    assert geometry(J)["profile"] is None and geometry(J)["sensor"]["topic"] == POINTS


def test_the_livox_profile_is_chosen_by_the_sensor():
    assert L.sensor_profile({"source": {"topic": "/livox/lidar", "type": "CustomMsg"}}, "rosbag") == "livox"
    assert L.sensor_profile({"source": {"topic": "/points", "frame_id": "livox_frame"}}, "rosbag") == "livox"
    assert L.sensor_profile({"source": {"topic": "/lidar/points", "type": "PointCloud2"}}, "rosbag") is None
    assert L.sensor_profile({"source": {"kind": "stray"}}, "stray") is None


def shutil_rmtree(path):
    import shutil

    shutil.rmtree(path)


def test_undistorted_frames_project_with_their_pinhole_k(tmp_path):
    """A job that undistorts (job.json "undistort") projects with frames/undistort.json's pinhole K and no
    distortion, as long as the record is of the job's calibration; another calibration's record fails."""
    J = tmp_path
    (J / "frames").mkdir()
    job = {"undistort": True}
    assert L.undistorted(J, {"undistort": False}, "abc") is None
    with pytest.raises(L.Failed, match="build again from extract"):
        L.undistorted(J, job, "abc")
    rec = {"version": steps.UNDISTORT_VERSION, "K": [[50.0, 0, 39.5], [0, 50.0, 29.5], [0, 0, 1]], "size": [80, 60],
           "calibration_sha256": "abc"}
    (J / "frames" / "undistort.json").write_text(json.dumps(rec))
    assert L.undistorted(J, job, "abc") == rec
    with pytest.raises(L.Failed, match="build again from extract"):
        L.undistorted(J, job, "other")
    cal = {"K": [[60.0, 0, 40], [0, 60.0, 30], [0, 0, 1]], "D": [0.1, 0, 0, 0], "distortion_model": "equidistant"}
    intr = L.intrinsics(None, "/cam", None, cal, "c.yaml", (80, 60), [], rec)
    assert intr["K"] == rec["K"] and intr["D"] == [] and intr["model"] is None and intr["size"] == [80, 60]
    assert intr["source"].startswith("undistorted frames (frames/undistort.json, from calibration c.yaml: K and D")
