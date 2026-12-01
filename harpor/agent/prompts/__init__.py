"""The agent prompts, with the path edits in CHANGES applied. README.md note 5 ("The prompt's source and edits") gives
the refinement prompt's source, license and reasons, and note 10 the articulation prompts'."""

from pathlib import Path

HERE = Path(__file__).resolve().parent
FILES = {"refinement": "refinement_prompt.md", "articulation": "articulation_prompt.md"}
FILE = FILES["refinement"]
WORK = ("The Codex CLI runs in the work folder itself, mounted at /work, so the paper's work/ prefix "
        "would point to /work/work.")
BUDGET_NOTE = ("HARPOR gives a build round 900 s (controller.BUDGET_S), not the paper's 600 s. The deadline in "
               "run_budget.json stays the authority, also for a repair with its own budget.")
CHANGES = {
    "refinement": [
        ("Read work/run_budget.json at launch.", "Read /work/run_budget.json at launch.", WORK),
        ("The full ten-minute (600-second) work", "The full fifteen-minute (900-second) work", BUDGET_NOTE),
    ],
    "articulation": [],
}
ROUNDS = {"repair": "repair_prompt.md", "replan": "replan_prompt.md"}  # an articulation's later rounds
BUDGET = "The budget is 900 seconds"  # the articulation prompt's budget sentence, which load and a repair round set
# The end of the repair template's first paragraph in the round right after a planning round, and only there.
PLAN = " The planning round before this one wrote /work/plan.md from the same check: follow it."
# Added to the first prompt of a session with rounds and to every round prompt (controller.prepare_session, run_rounds).
GUIDANCE = """
This session runs in rounds. After each build or repair the host checks the candidate against the
original and writes the check to evidence/round_NN.json. A failed check feeds a repair round. Repair
the reported issues while preserving the photographed object, and do not change the object's scale.
"""


LIDAR_INSPECT = """
LiDAR geometry (inspection only). This job has measured LiDAR returns, in meters, in frame W. The host scored the
original against them: original/previews/lidar/summary.json lists the surfaces, the regions where the mesh and the
returns disagree, and the surfaces with no returns, and original/previews/lidar/lidar_viewNN.png draws the returns on
the photos (red: the mesh sticks out toward the sensor, blue: it lies behind the measured surface, a cross: a miss).
Every review adds the same for the candidate (lidar.json and lidar_viewNN.png in its folder). Use them as evidence when
you judge the geometry. Their tolerances are not calibrated for this sensor, so the host reports LiDAR findings
without acting on them, and the LiDAR sculpt helper is off. A repair of a surface without returns is inferred from the
photos; say so in the hand-off reason.
"""
LIDAR_SCULPT = """
LiDAR geometry (sculpt). This job has measured LiDAR returns, in meters, in frame W. The host scored the original
against them: original/previews/lidar/summary.json lists the repair regions (id L1, L2, ...; status target, conflict or
observation; seed, normal and bounds in W; the median signed error in meters and a suggested operation), the surfaces
with no returns and any alignment notice. original/previews/lidar/lidar_viewNN.png draws the fitting returns on the
photos (red: the mesh sticks out toward the sensor, blue: it lies behind the measured surface, a cross: a miss).
input/lidar/ has the fitting returns themselves. The host keeps other views back and checks every hand-off on them.

Workflow for a target region:
1. Look at the overlays and the photos, and decide whether the region needs a flat or a curved repair.
2. Save the scene and run review; its folder gets lidar.json with each region's current fit and the correspondences
   the helper needs.
3. Run `lidar_sculpt --receipt <receipt> --patch <id> --op plane` for a flat surface, or `--op push` for a curved
   one (optional `--strength 0.5` for a half step). It edits /work/candidate.blend in place, keeps the rim, the seams,
   the UVs and the materials, and keeps the reviewed scene in sculpt/ for a rollback.
4. Review again. Keep the result when the region's error went down and nothing else got worse; checkpoint it. If it got
   worse, copy the scene from sculpt/<receipt>-before.blend back to /work/candidate.blend.
5. Finish. Name in the reason which repairs the LiDAR measured and which you inferred from the photos alone.

Example: `review` prints receipt r002-0123abcd4567 and "lidar L1 target (host-verifiable): ... median signed -9.8 mm;
suggested plane". Then `lidar_sculpt --receipt r002-0123abcd4567 --patch L1 --op plane`, `review` (now about 0 mm),
`checkpoint --receipt r003-... --defect "none open"`, and `finish --receipt r003-... --verdict complete --reason
"L1 flattened to the LiDAR returns (measured); texture of the lid cleaned (inferred)"`.

Do not sculpt a region of status conflict or observation, or for an alignment notice: those are registration or
coverage findings, not shape errors. A surface without returns can still get a photo-guided repair; it is inferred.
When no region is a target, do not run lidar_sculpt.
"""
# Added to an articulation's LiDAR part: the parts are separate objects, and a sculpt must not move a seam.
LIDAR_PARTS = """
In this articulation the LiDAR returns are scored with every part at rest (joint value 0). Sculpt only the surface of
one part at a time, and review again after it: a cut seam between two parts must stay closed. Finish articulated, not
complete.
"""


def lidar_text(mode, session="refinement"):
    """The prompt's LiDAR part for the session's effective mode (lidar_geometry.freeze): none without evidence. An
    articulation (session) adds LIDAR_PARTS, and its verdict is articulated."""
    text = {"inspect": LIDAR_INSPECT, "sculpt": LIDAR_SCULPT}.get(mode, "")
    if text and session == "articulation":
        text = text.replace("--verdict complete", "--verdict articulated") + LIDAR_PARTS
    return text


def original(mode="refinement"):
    return (HERE / FILES[mode]).read_text(encoding="utf-8")


def load(mode="refinement", budget_s=None):
    """The prompt for mode 'refinement' or 'articulation', with CHANGES applied. budget_s: an articulation's build
    budget, which replaces its budget sentence (BUDGET)."""
    text = original(mode)
    for old, new, _ in CHANGES[mode]:
        if text.count(old) != 1:
            raise ValueError(f"{FILES[mode]}: {old!r} occurs {text.count(old)} times, expected once")
        text = text.replace(old, new)
    if mode == "articulation" and budget_s is not None:
        if text.count(BUDGET) != 1:
            raise ValueError(f"{FILES[mode]}: {BUDGET!r} occurs {text.count(BUDGET)} times, expected once")
        text = text.replace(BUDGET, f"The budget is {budget_s:.0f} seconds")
    return text


def _best(best):
    """The sentence on the best candidate so far: best is {glb, round, passed}, with passing and required in an
    articulation (controller.best_candidate), or None."""
    if not best:
        return "No round has handed off a valid candidate yet."
    state = (f"{best['passing']} of {best['required']} required requirements pass" if "passing" in best else
             f"its check {'passed' if best['passed'] else 'did not pass'}")
    return (f"The best candidate so far is /work/{best['glb']}, from round {best['round']}; {state}. If a change makes "
            "the result worse, go back to it: start an empty scene, import that GLB, pack the images and save the scene "
            "as /work/candidate.blend.")


def round_prompt(budget_s, feedback, best, evidence, lidar=None, *, kind="repair", planned=False, mode="refinement"):
    """The prompt of a round after the first (controller.run_rounds). Each round is a new agent with no memory of the
    others, so the prompt carries the whole task. A refinement's repair is the refinement prompt and the host's
    feedback. An articulation's repair is the articulation prompt with its budget sentence (BUDGET) set to budget_s,
    then repair_prompt.md; its replan (kind) is replan_prompt.md alone.

    feedback: harpor.agent.validate.feedback of the last build or repair; best: the best candidate so far in work/
    (_best); evidence: the work/ path of the last check's report; lidar: the session's effective LiDAR mode
    (lidar_text); planned: the round before this repair was a planning round, whose plan (PLAN) was made from the
    same check.
    """
    if mode == "refinement":
        return (load() + lidar_text(lidar) + f"\nThis is a repair round with a {budget_s:.0f} second budget. The deadline "
                "in run_budget.json takes precedence. Continue from candidate.blend. Inspect the host's check "
                f"in {evidence}, fix the reported defects, then review and finish complete (or unchanged "
                "if no repair is supported).\n" + _best(best) + "\nHost feedback:\n" + feedback)
    text = (HERE / ROUNDS[kind]).read_text(encoding="utf-8").format(
        budget_s=budget_s, feedback=feedback.rstrip("\n"), best=_best(best), evidence=evidence,
        plan=PLAN if planned else "")
    if kind == "replan":
        return text
    return load("articulation", budget_s) + lidar_text(lidar, "articulation") + "\n" + text
