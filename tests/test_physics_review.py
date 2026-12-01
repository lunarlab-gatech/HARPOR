"""The articulation judge (harpor.agent.physics_review): its schema, how it feeds the rounds, its prompt and the
MuJoCo evidence that it judges."""

import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

from harpor.agent import controller, physics_review as P, validate
from harpor.fileio import write_json


def test_judgment_schema_and_failures_feed_repair_loop():
    report = {"outcome": "pass", "scope": "none", "findings": []}
    failed = P.parse(json.dumps({"outcome": "fail", "reason": "The lid detaches",
                                "findings": [{"link": "lid", "why": "It separates during motion", "repair": "Fix its hinge anchor"}]}))
    result = P.apply(report, failed)
    assert result["outcome"] == "fail" and result["scope"] == "local"
    assert "Fix its hinge anchor" in result["findings"][0]["why"]
    assert controller.next_round([{"kind": "build", "outcome": result["outcome"], "scope": result["scope"]}]) == "repair"
    missing = P.apply(report, {"outcome": "inconclusive", "reason": "No frames", "findings": []})
    assert missing["outcome"] == "fail" and missing["scope"] == "none"
    for value in ({"outcome": "pass", "reason": "ok", "findings": [{}]},
                  {"outcome": "fail", "reason": "bad", "findings": []},
                  {"outcome": "unknown", "reason": "bad", "findings": []}):
        with pytest.raises(ValueError):
            P.parse(json.dumps(value))


def test_visual_pass_does_not_override_mechanical_failure():
    report = {"outcome": "fail", "scope": "structural", "findings": [validate.finding("rest_collision")]}
    assert P.apply(report, {"outcome": "pass", "reason": "Looks plausible", "findings": []})["outcome"] == "fail"


def test_an_articulation_round_passes_only_when_articulated(tmp_path):
    """The judge runs in an articulation, whose rounds end with the verdict articulated: complete is not finished."""
    control = tmp_path / "control"
    control.mkdir()
    write_json(control / "manifest.json", {"mode": "articulation"})
    report = {"sha256": "a" * 64, "outcome": "pass", "scope": "none", "findings": [], "records": [], "surface": {}}
    assert validate.round_report(control, report, {"source": "finish", "verdict": "articulated"})["outcome"] == "pass"
    for verdict in ("complete", "unchanged", "needs_review"):
        r = validate.round_report(control, report, {"source": "finish", "verdict": verdict})
        assert r["outcome"] == "fail" and [f["code"] for f in r["findings"]] == ["not_finished"]


def test_controller_repairs_a_visual_failure_and_selects_verified_candidate(tmp_path, monkeypatch):
    from test_material_transfer import box
    from harpor.agent import tools

    (tmp_path / "control/physics").mkdir(parents=True)
    (tmp_path / "work/exports").mkdir(parents=True)
    write_json(tmp_path / "control/physics/config.json", {})
    write_json(tmp_path / "control/manifest.json", {"mode": "articulation"})
    original = box(tmp_path / "original.glb", (0.2, 0.2, 0.2))
    mesh = tmp_path / "work/exports/001.glb"
    mesh.write_bytes(original.read_bytes())
    pick = {"source": "finish", "verdict": "articulated", "glb": mesh, "reason": "repaired", "limitations": []}
    monkeypatch.setattr(controller, "select_deliverable", lambda *a: (pick, []))
    def mechanical(glb, *a, **k):
        return {"sha256": tools.sha256(glb), "outcome": "pass", "scope": "none", "findings": [], "records": [],
                "surface": {}, "errors": []}
    monkeypatch.setattr(validate, "check", mechanical)
    verdicts = iter([
        {"outcome": "fail", "reason": "Unstable", "findings": [{"link": None, "why": "It tips", "repair": "Fix the base"}]},
        {"outcome": "pass", "reason": "Stable", "findings": []}])
    monkeypatch.setattr(P, "check", lambda *a, **k: next(verdicts))
    first = controller.check_round(tmp_path, 1, "build")
    assert first["report"]["outcome"] == "fail"
    assert "Fix the base" in validate.feedback(first["report"])
    second = controller.check_round(tmp_path, 2, "repair")
    assert second["report"]["outcome"] == "pass"
    selected, candidate, _ = controller.select_candidate(tmp_path)
    assert selected["verdict"] == "articulated" and candidate["version"] == 2


def test_judge_uses_reference_and_simulation_and_redacts_answer(tmp_path, monkeypatch):
    from PIL import Image
    from harpor.agent import vlm

    (tmp_path / "control").mkdir()
    (tmp_path / "work/input").mkdir(parents=True)
    Image.new("RGB", (100, 100), "red").save(tmp_path / "work/input/photo.png")
    Image.new("RGB", (400, 300), "blue").save(tmp_path / "sheet.jpg")
    write_json(tmp_path / "control/manifest.json", {"source": "a box", "views": [{"image": "input/photo.png"}]})
    key = "sk-test-secret"
    (tmp_path / "key.env").write_text("OPENAI_API_KEY=" + key)
    calls = []
    def ask(k, prompt, image, effort=None):
        calls.append((k, prompt, image, effort))
        return json.dumps({"outcome": "pass", "reason": "Stable " + key[:7] + "\x1b" + key[7:], "findings": []})
    monkeypatch.setattr(vlm, "ask_astra", ask)
    sim = {k: {} for k in ("materials", "dynamics", "settling", "fixed_base")}
    config = {"agent": "astra", "effort": "xhigh", "key_file": str(tmp_path / "key.env")}
    result = P.judge(tmp_path, tmp_path, sim, config)
    assert result["outcome"] == "pass" and key not in json.dumps(result)
    assert "[redacted API key]" in result["reason"]
    assert calls[0][0] == key and "Measurements:" in calls[0][1] and len(calls[0][2]) > 1000
    assert calls[0][3] == "xhigh"  # the job's effort
    assert json.loads(calls[0][1].split("Measurements:\n")[1])["requirements"] == []
    # the span targets reach the judge with the measurements, so it can tell a real stop from a range cut short
    goals = [{"link": "lid", "does": "opens upward", "target_span": 4.712, "range": [0.0, 2.0], "unit": "rad"}]
    P.judge(tmp_path, tmp_path, sim, config, goals)
    assert json.loads(calls[1][1].split("Measurements:\n")[1])["requirements"] == goals
    assert "A range under its target is acceptable" in calls[1][1]
    # A Fable job's judge is Fable, at the job's effort, with the Anthropic key.
    from harpor.agent import tools
    (tmp_path / "key.env").write_text("ANTHROPIC_API_KEY=sk-ant-test")
    seen = []
    monkeypatch.setattr(vlm, "ask_claude", lambda k, p, i, model=None, effort=None: seen.append((k, model, effort))
                        or json.dumps({"outcome": "inconclusive", "reason": "unclear", "findings": []}))
    r = P.judge(tmp_path, tmp_path, sim, {**config, "agent": "fable"})
    assert (r["outcome"], seen) == ("inconclusive", [("sk-ant-test", tools.MODELS["fable"], "xhigh")])


def test_the_judge_gets_each_requirements_target_and_the_range_that_ran(tmp_path):
    """targets: one entry per hinge or slide with a requirement, with the part list's text and span target and the
    range that the sweep found clear, also for a part that the agent created under its reserve.
    A requirement whose link has no clear range has none."""
    def req(rid, part, **more):
        return {"id": rid, "part": part, "status": "found", "text": f"{part} moves", "test": {}, **more}
    reqs = [req("r1", "lid", test={"min_span": 4.712}), req("r2", "drawer"),
            req("r3", None, status="not_found", reserve="flap", text="folds", test={"min_span": 1.0}),
            req("r4", "knob"), req("r5", None, status="not_found")]
    (tmp_path / "control").mkdir()
    write_json(tmp_path / "control/parts.json", {"requirements": reqs})
    clear = lambda kind, limits, achieved: {"type": kind, "limits": limits, "achieved": achieved}  # noqa: E731
    report = {"clearance": {"lid": clear("revolute", [0.0, 1.0], [0.0, 1.0]),
                            "drawer": clear("prismatic", [0.0, 0.3], [0.0, 0.3]),
                            "flap": clear("revolute", [-1.0, 1.0], [-1.0, 1.0]),
                            "knob": clear("revolute", [0.0, 1.0], None)}}
    assert P.targets(tmp_path / "control", report) == [
        {"link": "lid", "does": "lid moves", "target_span": 4.712, "range": [0.0, 1.0], "unit": "rad"},
        {"link": "drawer", "does": "drawer moves", "target_span": None, "range": [0.0, 0.3], "unit": "m"},
        {"link": "flap", "does": "folds", "target_span": 1.0, "range": [-1.0, 1.0], "unit": "rad"}]
    assert P.targets(tmp_path / "control", {}) == []


def test_session_preparation_uses_placed_mass_and_preserves_predictions(tmp_path, monkeypatch):
    from test_material_transfer import box, prediction

    job, root = tmp_path / "job", tmp_path / "session"
    (job / "run/vomp").mkdir(parents=True)
    for folder in ("control", "work/input", "session"):
        (root / folder).mkdir(parents=True)
    write_json(job / "job.json", {"articulated": False})
    write_json(job / "run/vomp/summary.json", {"config": "test", "rigid_body": {"mass": 600}})
    np.savez(job / "run/vomp/voxels.npz", **prediction())
    pose = {"rotation_wxyz": [1, 0, 0, 0], "translation": [1, 2, 3], "scale": [2]}
    write_json(job / "run/placement.json", {"pose": pose})
    box(root / "original.glb", (2, 2, 2), (-1, -2, 3))
    (root / "session/prompt.txt").write_text("Refine this mesh.")
    monkeypatch.setattr("harpor.webapp.physics_auto.up_hint", lambda run: (np.array([0, 0, 1]), {}))
    P.prepare(root, job, tmp_path / "key.env", "astra")
    summary = json.loads((root / "work/input/physics.json").read_text())
    assert summary["rigid_body"]["mass"] == pytest.approx(4800, rel=0.06)
    assert summary["rigid_body"]["com"] == pytest.approx([-1, -2, 3])
    assert json.loads((job / "run/vomp/summary.json").read_text())["rigid_body"]["mass"] == 600
    assert P.enabled(root / "control") and "Physics supervision" in (root / "session/prompt.txt").read_text()


@pytest.mark.parametrize("kind", ["rigid", "articulated"])
def test_real_settling_and_motion_evidence(tmp_path, monkeypatch, kind):
    pytest.importorskip("mujoco")
    from harpor.physics import supervise, mjcf
    from test_sim_check import chest, hull_parts
    from test_material_transfer import box, prediction

    glb = chest(tmp_path) if kind == "articulated" else box(tmp_path / "box.glb", (0.3, 0.2, 0.2))
    from harpor.parts import joints
    from harpor.physics import align
    doc, binary = align.read_glb(glb)
    align.write_glb(glb, joints.write_joints(doc, joints.transform(joints.read_joints(doc), np.eye(4), "W")), binary)
    # chest is authored in S. The supervisor accepts W, so choose its existing +Z as up.
    source = tmp_path / "materials"
    source.mkdir()
    # VoMP predicts the whole object once (material_transfer.load_predictions): for the chest, a voxel in the body
    # at 600 kg/m3 and one in the lid at 1000, so each link takes the nearest of them.
    write_json(source / "config.json", {"up": [0, 0, 1], "articulated": kind != "rigid",
                                        "predictions": {"": "voxels_00.npz"}})
    write_json(source / "summary.json", {"config": "test"})
    whole = prediction()
    if kind == "articulated":
        body, lid = prediction((0, 0, 0.15), 600), prediction((0, 0, 0.32), 1000)
        whole = {k: np.concatenate([body[k], lid[k]]) for k in body}
    np.savez(source / "voxels_00.npz", **whole)
    build = mjcf.build
    monkeypatch.setattr(mjcf, "build", lambda *a, **k: build(*a, decompose=hull_parts, **k))
    # Exercise real dynamics, frames and clips. This needs a working local GL context.
    result = supervise.run(glb, source, tmp_path / "out", "a" * 64)
    assert result["asset_sha256"] == "a" * 64
    assert len(result["settling"]["states"]) == 13
    assert result["settling"]["gravity"] == [0, 0, -9.81]
    assert len(result["clips"]) >= (1 if kind == "rigid" else 2)
    assert (tmp_path / "out" / result["sheet"]).is_file()
    assert all((tmp_path / "out" / name).stat().st_size > 1000 for name in result["clips"].values())
    if kind == "articulated":
        assert result["dynamics"]["joints"]
        links = result["materials"]["links"]
        assert links["lid"]["median"]["density_kg_m3"] == 1000
        assert links["body"]["median"]["density_kg_m3"] == links["drawer"]["median"]["density_kg_m3"] == 600


def test_the_judge_gets_more_time_for_many_joints_and_shares_the_hulls(tmp_path, monkeypatch):
    """The MuJoCo run of the judge gets TIMEOUT_S, plus PER_JOINT_S for each hinge or slide past the fourth (fixed
    joints do not count), and runs with HARPOR_HULL_CACHE set to the session's control/hulls."""
    from harpor.agent import tools

    (tmp_path / "control" / "physics").mkdir(parents=True)
    write_json(tmp_path / "control" / "physics" / "config.json", {})
    glb = tmp_path / "candidate.glb"
    glb.write_bytes(b"glb")
    monkeypatch.setenv("HARPOR_MUJOCO", "python3")
    seen = []

    def run(cmd, log, timeout, cwd=None, env=None):
        seen.append((timeout, env["HARPOR_HULL_CACHE"]))
        raise ValueError("no MuJoCo in this test")

    monkeypatch.setattr(tools, "_run", run)
    hinge = {"type": "revolute"}
    report = {"joints": {**{f"wheel_{k}": hinge for k in range(7)}, "plate": {"type": "fixed"}}, "clearance": {}}
    judgment = P.check(tmp_path, glb, report)
    assert judgment["outcome"] == "inconclusive"
    assert judgment["reason"] == "Physics supervision unavailable: ValueError: no MuJoCo in this test"
    assert seen == [(P.TIMEOUT_S + 3 * P.PER_JOINT_S, str(tmp_path / "control" / "hulls"))]
    P.check(tmp_path, glb, {"joints": {"lid": hinge}, "clearance": {}})
    assert seen[-1][0] == P.TIMEOUT_S

    def slow(cmd, log, timeout, cwd=None, env=None):
        raise subprocess.TimeoutExpired(cmd, timeout)

    monkeypatch.setattr(tools, "_run", slow)
    judgment = P.check(tmp_path, glb, report)
    assert judgment["reason"] == "Physics supervision unavailable: the MuJoCo run took longer than 780 s"


def test_a_judge_without_a_verdict_still_fails_the_round_on_a_numerical_finding(tmp_path, monkeypatch):
    """A model request that does not complete, or an answer that cannot be used, leaves no verdict. The simulation's
    numerical findings (here a joint test's) still fail the round with their repairs, so a repair round follows, and
    the clips are published; with no numerical finding the round is inconclusive, as before."""
    from harpor.agent import tools

    (tmp_path / "control" / "physics").mkdir(parents=True)
    (tmp_path / "work").mkdir()
    write_json(tmp_path / "control" / "physics" / "config.json", {})
    glb = tmp_path / "candidate.glb"
    glb.write_bytes(b"glb")
    sha = tools.sha256(glb)
    monkeypatch.setenv("HARPOR_MUJOCO", "python3")
    found = []

    def run(cmd, log, timeout, cwd=None, env=None):
        out = Path(cmd[cmd.index("--out") + 1])
        (out / "sheet.jpg").write_bytes(b"jpg")
        (out / "settle.mp4").write_bytes(b"mp4")
        write_json(out / "report.json", {"asset_sha256": sha, "dynamics": {"findings": found},
                                         "settling": {"warnings": []}, "sheet": "sheet.jpg",
                                         "clips": {"settle": "settle.mp4"}})
        return 0

    def incomplete(*a, **k):
        raise SystemExit("gpt-6.2-astra's answer is incomplete (max_output_tokens)")

    monkeypatch.setattr(tools, "_run", run)
    monkeypatch.setattr(P, "judge", incomplete)
    monkeypatch.setattr(P, "targets", lambda control, report: [])
    report = {"outcome": "pass", "scope": "none", "findings": [], "joints": {"wheel": {"type": "revolute"}},
              "clearance": {}}
    judgment = P.check(tmp_path, glb, report)
    assert judgment["outcome"] == "inconclusive" and judgment["findings"] == []
    assert judgment["reason"] == ("The physics VLM request did not complete: gpt-6.2-astra's answer is incomplete "
                                  "(max_output_tokens)")
    applied = P.apply(report, judgment)
    assert [f["code"] for f in applied["findings"]] == ["physics_unassessed"] and applied["scope"] == "none"

    found.append({"link": "wheel", "why": "wheel reached 1% of its range.",
                  "repair": "Free the wheel from the frame."})
    judgment = P.check(tmp_path, glb, report)
    assert judgment["outcome"] == "fail" and judgment["reason"].startswith("The physics VLM request did not complete")
    assert judgment["findings"] == [{"link": "wheel", "why": "wheel reached 1% of its range.",
                                     "repair": "Free the wheel from the frame."}]
    assert (tmp_path / "work" / judgment["evidence"] / "settle.mp4").read_bytes() == b"mp4"
    applied = P.apply(report, judgment)
    assert [f["code"] for f in applied["findings"]] == ["physics_implausible"] and applied["scope"] == "local"
    assert applied["findings"][0]["why"].endswith("Repair: Free the wheel from the frame.")
    assert controller.next_round([{"kind": "build", "outcome": applied["outcome"], "scope": applied["scope"]}]) == "repair"

    def unusable(*a, **k):
        raise ValueError("the judge gave no usable answer twice; the second time: the answer holds no JSON object")

    monkeypatch.setattr(P, "judge", unusable)
    judgment = P.check(tmp_path, glb, report)
    assert judgment["outcome"] == "fail" and len(judgment["findings"]) == 1
    assert judgment["reason"] == ("Physics supervision unavailable: ValueError: the judge gave no usable answer twice; "
                                  "the second time: the answer holds no JSON object")


def test_an_unusable_judgment_is_asked_again_with_the_reason(tmp_path, monkeypatch):
    """A pass with findings is not a judgment: the second request says why the first answer could not be used. Each
    answer is kept beside the frames (host-only), and two unusable answers say what the second one lacked."""
    from PIL import Image
    from harpor.agent import vlm

    (tmp_path / "control").mkdir()
    (tmp_path / "work/input").mkdir(parents=True)
    Image.new("RGB", (100, 100), "red").save(tmp_path / "work/input/photo.png")
    Image.new("RGB", (400, 300), "blue").save(tmp_path / "sheet.jpg")
    write_json(tmp_path / "control/manifest.json", {"source": "a chair", "views": [{"image": "input/photo.png"}]})
    (tmp_path / "key.env").write_text("ANTHROPIC_API_KEY=sk-ant-test")
    noted = json.dumps({"outcome": "pass", "reason": "Stable", "findings": [
        {"link": "lever", "why": "It moves little", "repair": "Widen its range"}]})
    good = json.dumps({"outcome": "pass", "reason": "Stable", "findings": []})
    answers, prompts = [noted, good], []
    monkeypatch.setattr(vlm, "ask_claude", lambda k, p, i, model=None, effort=None: prompts.append(p) or answers.pop(0))
    sim = {k: {} for k in ("materials", "dynamics", "settling", "fixed_base")}
    config = {"agent": "fable", "effort": "xhigh", "key_file": str(tmp_path / "key.env")}
    result = P.judge(tmp_path, tmp_path, sim, config)
    assert (result["outcome"], result["attempts"]) == ("pass", 2)
    assert "For a pass, findings is an empty list" in prompts[0]
    assert prompts[1].endswith("Your previous answer could not be used: a passing judgment cannot have unresolved "
                               "findings. Answer with the JSON object of the schema only.")
    assert [(tmp_path / f"answer_{n}.txt").read_text() for n in (1, 2)] == [noted, good]
    answers[:] = [noted, noted]
    with pytest.raises(ValueError, match="no usable answer twice; the second time: a passing judgment cannot"):
        P.judge(tmp_path, tmp_path, sim, config)

