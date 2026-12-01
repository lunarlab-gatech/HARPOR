import json

import numpy as np
import pytest
import trimesh

from harpor import frames
from harpor.physics import material_transfer as M
from harpor.webapp import jobs, steps


def box(path, extent=(1, 1, 1), center=(0, 0, 0)):
    mesh = trimesh.creation.box(extent)
    mesh.vertices = frames.w_to_gltf(mesh.vertices + center)
    mesh.visual = trimesh.visual.TextureVisuals(material=trimesh.visual.material.PBRMaterial())
    mesh.export(path)
    return path


def prediction(center=(0, 0, 0), density=600):
    return {"centers": np.array([center], float), "density": np.array([density]),
            "youngs_modulus": np.array([2e9]), "poisson_ratio": np.array([0.3])}


def test_prediction_coordinates_include_the_placement():
    pose = {"rotation_wxyz": [0.5, 0.5, 0.5, 0.5], "translation": [1, 2, 3], "scale": [2, 3, 4]}
    points = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]])
    from harpor.stage_a.place import canonical_glb_to_w
    expected = canonical_glb_to_w(frames.w_to_gltf(points), pose)
    assert np.allclose(M.prediction_centers(points, pose), expected)
    assert np.allclose(np.linalg.norm(M.prediction_centers(points, pose) -
                                     M.prediction_centers([[0, 0, 0]], pose), axis=1), [2, 3, 4])


def test_final_geometry_recomputes_mass_and_inertia(tmp_path):
    small = box(tmp_path / "small.glb")
    big = box(tmp_path / "big.glb", (2, 2, 2), (3, 0, 0))
    original, predictions = {"config": "test"}, {"": prediction()}
    a = M.transfer(small, tmp_path / "a", original, predictions, np.eye(4))["rigid_body"]
    b = M.transfer(big, tmp_path / "b", original, predictions, np.eye(4))["rigid_body"]
    assert b["mass"] == pytest.approx(a["mass"] * 8)
    assert b["com"] == pytest.approx([3, 0, 0])
    assert np.array(b["inertia"]) == pytest.approx(np.array(a["inertia"]) * 32)


def test_each_link_takes_the_nearest_whole_object_prediction(tmp_path, monkeypatch):
    """Each link GLB is voxelized on its own grid, and its voxels take the nearest prediction of the whole object:
    the sets of predictions are pooled, so the name of a set, a link's name too, picks nothing. The summary sums the
    links, and a link without voxels goes to links_skipped."""
    body = box(tmp_path / "body.glb", center=(0, 0, 0))
    lid = box(tmp_path / "lid.glb", center=(1.125, 0, 0))  # 1/8 m from the body: no voxel is as near to both
    # The sets are named after the other link: a lookup by link name would swap the materials.
    predictions = {"lid": prediction((0, 0, 0), 600), "body": prediction((1.125, 0, 0), 7800)}
    out = tmp_path / "out"
    summary = M.transfer(body, out, {"config": "test"}, predictions, np.eye(4), [body, lid])
    links = summary["links"]
    assert links["body"]["median"]["density_kg_m3"] == 600 and links["lid"]["median"]["density_kg_m3"] == 7800
    assert links["lid"]["rigid_body"]["mass"] / links["body"]["rigid_body"]["mass"] == pytest.approx(13)
    assert summary["rigid_body"]["mass"] == pytest.approx(links["body"]["rigid_body"]["mass"] +
                                                          links["lid"]["rigid_body"]["mass"])
    assert summary["rigid_body_covers"] == ["body", "lid"] and summary["links_skipped"] == {}
    assert summary["voxels_predicted"] == 2 and summary["config"] == "test" and "material_transfer" in summary
    assert json.loads((out / "summary.json").read_text()) == summary and not (out / "voxels.npz").exists()
    for name in ("body", "lid"):
        s = json.loads((out / "vomp" / name / "summary.json").read_text())
        assert s["rigid_body"] == links[name]["rigid_body"] and (out / "vomp" / name / "voxels.npz").is_file()

    def voxels(glb, real=M.occupied_voxels):  # a thin lid can give no occupied voxel
        if glb == lid:
            raise ValueError("no voxel")
        return real(glb)

    monkeypatch.setattr(M, "occupied_voxels", voxels)
    summary = M.transfer(body, out, {"config": "test"}, predictions, np.eye(4), [body, lid])
    assert summary["rigid_body_covers"] == ["body"] and summary["links_skipped"] == {"lid": "ValueError: no voxel"}
    assert not (out / "vomp" / "lid").exists()
    with pytest.raises(ValueError, match="no link a result"):
        M.transfer(body, out, {"config": "test"}, predictions, np.eye(4), [lid])
    with pytest.raises(ValueError, match="no link GLBs"):
        M.transfer(body, out, {"config": "test"}, predictions, np.eye(4), [])


def test_combine_links_weights_each_voxel_by_its_volume(tmp_path):
    # A wooden body on a 10 cm grid and a steel handle on a 1 mm grid give as many voxels each, but the
    # handle is a millionth of the volume: the object's median density is the wood's.
    from test_physics import fake_vomp_link

    grid = np.array(np.meshgrid(range(10), range(10), range(10), indexing="ij")).reshape(3, -1).T + 0.5
    fake_vomp_link(tmp_path / "vomp" / "body", grid * 0.1, 600.0, 0.1)
    fake_vomp_link(tmp_path / "vomp" / "handle", grid * 0.001 + [1.0, 0, 0], 7800.0, 0.001)
    s = M.combine_links(tmp_path, ["body", "handle"], tmp_path / "parts.glb", "test", {"lid": "ValueError: no voxel"})
    assert s["median"]["density_kg_m3"] == 600.0 and s["p05_p95"]["density_kg_m3"] == [600.0, 600.0]
    assert s["voxels_occupied"] == 2000 and s["voxel_edge_m"] == 0.1
    assert s["rigid_body_covers"] == ["body", "handle"] and s["links_skipped"] == {"lid": "ValueError: no voxel"}

    v = np.array([3.0, 1.0, 2.0, 4.0])
    assert M.weighted_percentile(v, np.ones(4), [0, 25, 50, 75, 100]).tolist() == [1, 1, 2, 3, 4]
    assert M.weighted_percentile(v, np.ones(4), 50) == np.percentile(v, 50, method="inverted_cdf")
    assert M.weighted_percentile(v, [1, 1, 1, 7], 50) == 4.0


def test_material_stage_order_and_retry_preservation(tmp_path):
    """VoMP runs on the canonical mesh right after sam3d, for every job, and before the agent. A retry from the
    agent keeps its predictions and clears the physics made from them; a retry from vomp clears the predictions."""
    assert steps.NAMES.index("vomp") == steps.NAMES.index("sam3d") + 1
    assert steps.NAMES.index("vomp") < steps.NAMES.index("agent") < steps.NAMES.index("align")
    (tmp_path / "job.json").write_text(json.dumps({}))
    assert steps.skip("vomp", tmp_path) is None
    for folder in ("run/vomp", "physics"):
        (tmp_path / folder).mkdir(parents=True)
        (tmp_path / folder / "summary.json").write_text("{}")
    jobs._clear(tmp_path, steps.NAMES[steps.NAMES.index("agent"):])
    assert steps.done("vomp", tmp_path)
    assert not (tmp_path / "physics").exists()
    jobs._clear(tmp_path, steps.NAMES[steps.NAMES.index("vomp"):])
    assert not steps.done("vomp", tmp_path) and not (tmp_path / "run/vomp").exists()
