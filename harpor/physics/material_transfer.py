"""Reuse Stage A's VoMP predictions on the final geometry, without loading VoMP again.

VoMP's predictions are in the canonical GLB's Blender frame. They move into W with the placement's pose
(scale, rotation and shift), then the final alignment moves them into S. Each occupied voxel of the final
mesh takes its nearest prediction's material. Mass and inertia are recomputed from those voxels, so they
reflect the final geometry and scale. Material transfer is a spatial approximation: newly created
geometry inherits nearby materials.

An articulated object (README.md note 10) is transferred per link. VoMP runs once, on the whole canonical
mesh, so each link GLB of harpor.physics.align --links-out is voxelized on its own grid and its voxels take the
nearest prediction of the whole object. Each link gets OUT/vomp/<link>/voxels.npz and summary.json, and
OUT/summary.json describes the whole object (combine_links): rigid_body is the sum of the links (mass.combine)
and rigid_body_covers names them; median and p05_p95 are over all the links' voxels, each weighted by its
volume h^3, since every link has its own grid and a small handle gives about as many voxels as the body; links
holds each link's median, p05_p95, rigid_body, voxels_occupied, voxel_edge_m and
nearest_prediction_max_dist_voxels. A link that gives no occupied voxel (a thin lid can) goes to links_skipped
with the reason and is missing from rigid_body; harpor.physics.mjcf gives it a hull inertial at the median density.
"""

import json
import shutil
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from harpor import frames
from harpor.physics.align import load_w
from harpor.physics.mass import combine, mass_properties
from harpor.physics.vomp_run import FIELDS
from harpor.stage_a.place import canonical_glb_to_w


def prediction_centers(centers, pose):
    """Canonical Blender coordinates -> frame W, including the fitted scale. transfer moves them on into S."""
    return canonical_glb_to_w(frames.w_to_gltf(centers), pose)


def occupied_voxels(glb, resolution=64):
    """Filled surface voxelization in simulator axes, bounded by the longest dimension."""
    import trimesh

    vertices, faces = load_w(glb)
    h = float(np.ptp(vertices, axis=0).max()) / resolution
    if not np.isfinite(h) or h <= 0:
        raise ValueError(f"{glb} has no finite extent")
    mesh = trimesh.Trimesh(vertices, faces, process=False)
    centers = mesh.voxelized(h).fill().points
    if not len(centers):
        raise ValueError(f"{glb} gives no occupied voxel")
    return centers, h


def load_predictions(job_dir):
    """(summary, {"": voxel arrays in W}) of the job's VoMP run (run/vomp) on the canonical mesh: one set of
    predictions, the whole object's, for a rigid and an articulated job alike (transfer pools the sets it gets)."""
    J = Path(job_dir)
    source = J / "run" / "vomp"
    if not (source / "summary.json").is_file():
        raise ValueError("Material predictions are missing; resume from the vomp stage")
    original = json.loads((source / "summary.json").read_text())
    pose = json.loads((J / "run/placement.json").read_text())["pose"]
    with np.load(source / "voxels.npz") as z:
        centers = prediction_centers(z["centers"], pose)
        predictions = {"centers": centers, **{key: np.asarray(z[key], float) for _, key in FIELDS}}
    return original, {"": predictions}


def weighted_percentile(values, weights, q):
    """Percentiles q (0 to 100) of values that count with these weights: for each q, the smallest value whose
    cumulative weight share reaches q / 100 (numpy's inverted_cdf method when the weights are equal)."""
    order = np.argsort(values, kind="stable")
    v, cw = np.asarray(values, float)[order], np.cumsum(np.asarray(weights, float)[order])
    i = np.searchsorted(cw / cw[-1], np.asarray(q, float) / 100 - 1e-12)
    return v[np.minimum(i, len(v) - 1)]


def combine_links(out, names, glb, config, skipped=None):
    """The whole object's summary from out/vomp/<name>/summary.json and voxels.npz of each link in names (see the
    module docstring). skipped: {link: why} of the links without a result."""
    out = Path(out)
    links, sums, values, volume = {}, [], {k: [] for _, k in FIELDS}, []
    for name in names:
        d = out / "vomp" / name
        s = json.loads((d / "summary.json").read_text())
        with np.load(d / "voxels.npz") as v:
            for _, k in FIELDS:
                values[k].append(np.asarray(v[k], float).reshape(-1))
            volume.append(np.full(len(values["density"][-1]), float(np.prod(np.broadcast_to(v["h"], (3,))))))
        links[name] = {k: s[k] for k in ("median", "p05_p95", "rigid_body", "voxels_occupied", "voxel_edge_m",
                                         "nearest_prediction_max_dist_voxels")}
        sums.append(s)
    values = {k: np.concatenate(v) for k, v in values.items()}
    volume = np.concatenate(volume)  # each voxel weighs its own volume, whatever its link's grid
    return {
        "glb": str(Path(glb).resolve()),
        "config": config,
        "voxels_occupied": sum(s["voxels_occupied"] for s in sums),
        "voxels_predicted": max(s["voxels_predicted"] for s in sums),  # every link draws on the same predictions
        "nearest_prediction_max_dist_voxels": max(s["nearest_prediction_max_dist_voxels"] for s in sums),
        "voxel_edge_m": max(s["voxel_edge_m"] for s in sums),  # the coarsest link grid
        "median": {f: float(weighted_percentile(values[k], volume, 50)) for f, k in FIELDS},
        "p05_p95": {f: weighted_percentile(values[k], volume, [5, 95]).tolist() for f, k in FIELDS},
        "rigid_body": combine([s["rigid_body"] for s in sums]),
        "rigid_body_covers": list(names),
        "links": links,
        "links_skipped": dict(skipped or {}),
    }


def transfer(glb, out, original, predictions, transform, links=None):
    """Transfer VoMP's predictions of the whole object to a mesh in transform's frame (see the module docstring).
    predictions: {name: {centers in W, and one array per material field}}, as load_predictions gives them; the sets
    are pooled, so every voxel, of any link, takes the nearest prediction of them all. links: the link GLBs of an
    articulated object, in the mesh's frame, each transferred on its own; None for one rigid body."""
    glb, out = Path(glb), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").unlink(missing_ok=True)
    provenance = {"method": "nearest pre-refinement voxel; final geometry revoxelized",
                  "prediction_seconds": original.get("seconds", {})}
    values = {k: np.concatenate([np.asarray(p[k]) for p in predictions.values()])
              for k in ("centers", *(key for _, key in FIELDS))}
    centers = frames.transform_points(transform, values["centers"])
    if not len(centers) or not np.isfinite(centers).all():
        raise ValueError("Material predictions contain no finite voxel centers")
    tree = cKDTree(centers)

    def record(mesh, dest):
        occupied, h = occupied_voxels(mesh)
        distances, idx = tree.query(occupied)
        material = {key: values[key][idx] for _, key in FIELDS}
        dest.mkdir(parents=True, exist_ok=True)
        np.savez(dest / "voxels.npz", centers=occupied, h=h, **material)
        return {
            "glb": str(Path(mesh).resolve()), "config": original["config"],
            "voxels_occupied": len(occupied), "voxels_predicted": len(centers),
            "nearest_prediction_max_dist_voxels": float(distances.max() / h), "voxel_edge_m": h,
            "median": {field: float(np.median(material[key])) for field, key in FIELDS},
            "p05_p95": {field: np.percentile(material[key], [5, 95]).tolist() for field, key in FIELDS},
            "rigid_body": mass_properties(occupied, material["density"], h),
            "material_transfer": provenance,
        }

    if links is None:
        summary = record(glb, out)
    else:
        shutil.rmtree(out / "vomp", ignore_errors=True)
        if not links:
            raise ValueError("The aligned object has no link GLBs")
        done, skipped = [], {}
        for link in links:
            try:
                s = record(link, out / "vomp" / link.stem)
            except (ValueError, RuntimeError) as e:
                skipped[link.stem] = f"{type(e).__name__}: {e}"
                continue
            (out / "vomp" / link.stem / "summary.json").write_text(json.dumps(s, indent=1))
            done.append(link.stem)
        if not done:
            raise ValueError(f"Material transfer gave no link a result: {skipped}")
        summary = {**combine_links(out, done, glb, original["config"], skipped), "material_transfer": provenance}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(f"Pre-refinement materials transferred: mass {summary['rigid_body']['mass']:.3f} kg")
    return summary


def transfer_job(job_dir):
    """Write final simulator properties using the predictions made before refinement: per link (physics/links, from
    the align stage) for an articulated job (job.json "articulated")."""
    J = Path(job_dir)
    original, predictions = load_predictions(J)
    out = J / "physics"
    alignment = json.loads((out / "aligned.json").read_text())
    job = J / "job.json"
    articulated = job.is_file() and json.loads(job.read_text()).get("articulated") is True
    links = sorted((out / "links").glob("*.glb")) if articulated else None
    return transfer(out / "aligned.glb", out, original, predictions, alignment["T_s_from_w"], links)
