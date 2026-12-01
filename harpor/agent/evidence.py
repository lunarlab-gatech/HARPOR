"""The evidence of a session in rounds, root/control/evidence.json (paper A.1 and A.3; README.md notes 5 and 10).

The controller writes it after every round (controller.run_rounds), so a session that stops keeps what its rounds
found, and once more with the choice of its deliverable (controller.select_candidate). It holds no trajectory. Its
parts follow the paper's representation:

  requirements  S: the requirements of control/parts.json
  candidates    one entry per stored candidate (controller.store_candidate), oldest first, with the agent's verdict,
                reason and limitations, the surface report against the original (harpor.agent.surface), and the
                findings, errors, scope and outcome of its round; an articulation's candidate also holds MuJoCo's
                runtime configuration, and
                  mechanisms  K: its joints, m1, m2, ... in the GLB's order, with origin and axis in W, limits and
                              the reference of the clearance search (control/ranges.json)
                  entities    X: its links
                  gamma       the relations: each found requirement's mechanism and link, with the native area
                              that the link keeps (harpor.agent.surface)
                  records     E: each requirement's record (harpor.agent.validate.record), with its outcome
                              unassessed, pass, fail or inconclusive
                  physics_review  the judge's verdict on the MuJoCo frames (harpor.agent.physics_review)
  requirements  an articulation's requirements (control/parts.json); [] for a refinement
  rounds        result.json's rounds
  selected      controller.select_candidate's choice, null until the session ends
  lidar         the session's LiDAR geometry (harpor.agent.lidar_geometry): requested and effective mode, status and
                reason, evidence and settings key, the settings used, the split, the baseline's regions and, once the
                deliverable is chosen, the winner's hash with its before and after values, coverage and reason; null
                for a session without it

Each candidate also holds lidar, its LiDAR check (status, regions with their gains and coverage, resolved targets).
An articulation's records belong to one candidate: each candidate's come from the check of its own bytes, so a
changed build starts at unassessed (paper A.3), and a candidate whose check never ended keeps every record
unassessed.
"""

from pathlib import Path

import numpy as np

from harpor.agent import validate
from harpor.fileio import read_json, write_json
from harpor.parts import joints as J

CANDIDATE_KEYS = ("version", "round", "kind", "glb", "from", "sha256", "source", "agent_verdict", "reason",
                  "limitations")


def diagonal(original):
    """D of root/original.glb, the diagonal of its box after the node transforms; None when it cannot be read."""
    from harpor.agent.controller import box_extents  # the controller imports this module

    try:
        return float(np.linalg.norm(box_extents(original)))
    except Exception:  # noqa: BLE001 - the evidence is written without it
        return None


LIDAR_KEYS = ("status", "mode", "key", "regions", "protected", "silhouettes", "targets", "resolved", "gain_m",
              "regressed", "error", "reason")


def mechanisms(report):
    """K of a candidate's report (see the module docstring)."""
    joints = report.get("joints") if isinstance(report.get("joints"), dict) else {}
    clearance = report.get("clearance") or {}
    rows = [(child, j) for child, j in joints.items() if isinstance(j, dict)]
    return [{"id": f"m{k}", "link": child, "parent": j.get("parent"), "type": j.get("type"),
             "origin_w": j.get("origin"), "axis_w": j.get("axis"),
             "range": None if j.get("type") in J.STATIC else [j.get("lower"), j.get("upper")],
             "reference_range": (clearance.get(child) or {}).get("reference")}
            for k, (child, j) in enumerate(rows, 1)]


def gamma(records, mechs, surface):
    """The relations of each found requirement: the mechanism of its link, the link and the native area it keeps."""
    by_link, kept = {m["link"]: m["id"] for m in mechs}, surface.get("links") or {}
    return [{"requirement": r["requirement"], "mechanism": by_link.get(r["target"][0]), "link": r["target"][0],
             "faces_area_m2": (kept.get(r["target"][0]) or {}).get("kept")} for r in records if r["target"]]


def candidate(cand, requirements=()):
    """A stored candidate's entry (see the module docstring). cand: its record in control/candidates; requirements:
    an articulation's (validate.requirements), which add its K, X, gamma, records and judge."""
    report = cand.get("report") or {}
    lid = report.get("lidar")
    out = {**{k: cand.get(k) for k in CANDIDATE_KEYS}, "surface": report.get("surface") or {},
           "findings": report.get("findings") or [],
           "errors": report.get("errors") or [], "scope": report.get("scope"), "outcome": report.get("outcome"),
           "lidar": None if lid is None else {k: lid.get(k) for k in LIDAR_KEYS if k in lid}}
    if requirements:
        records = report.get("records") or [validate.record(r) for r in requirements]
        mechs = mechanisms(report)
        out.update(runtime=(report.get("sim") or {}).get("runtime") or {}, mechanisms=mechs,
                   entities={"links": list(report.get("links") or [])},
                   gamma=gamma(records, mechs, out["surface"]), records=records,
                   physics_review=report.get("physics_review"))
    return out


def lidar(root, candidates, selected):
    """The session's LiDAR entry (see the module docstring), or None."""
    from harpor.agent import lidar_geometry

    control = Path(root) / "control"
    m = lidar_geometry.manifest(control)
    if m is None:
        return None
    base = read_json(control / "lidar" / "baseline.json") or {}
    out = {"mode": m.get("mode"), "status": m.get("status"), "reason": m.get("reason"), "key": m.get("key"),
           "settings": m.get("settings"), "split": m.get("split"), "groups": m.get("groups"), "views": m.get("views"),
           "baseline": {k: base.get(k) for k in ("regions", "unobserved", "alignment", "views") if k in base},
           "winner": None}
    version = (selected or {}).get("version")
    win = next((c for c in candidates if c.get("version") == version), None) if version else None
    if win is not None:
        lid = (win.get("report") or {}).get("lidar") or {}
        out["winner"] = {"version": version, "sha256": win.get("sha256"), "evidence_key": lid.get("key"),
                         "status": lid.get("status"), "regions": lid.get("regions"), "resolved": lid.get("resolved"),
                         "gain_m": lid.get("gain_m"), "why": (selected or {}).get("why")}
    return out


def build(root, rounds, candidates, selected=None):
    """The evidence (see the module docstring). rounds: result.json's; candidates: the records of control/candidates;
    selected: controller.select_candidate's choice, or None while the rounds run."""
    root = Path(root)
    control = root / "control"
    manifest, requirements = read_json(control / "manifest.json"), validate.requirements(control)
    return {"version": 4, "object": manifest.get("source") if isinstance(manifest, dict) else None,
            "diagonal_m": diagonal(root / "original.glb"), "requirements": requirements,
            "candidates": [candidate(c, requirements) for c in candidates], "rounds": rounds, "selected": selected,
            "lidar": lidar(root, candidates, selected)}


def write(root, rounds, candidates, selected=None):
    """Write root/control/evidence.json (build)."""
    write_json(Path(root) / "control" / "evidence.json", build(root, rounds, candidates, selected))
