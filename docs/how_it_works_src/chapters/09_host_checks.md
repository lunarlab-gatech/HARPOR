# Host checks, the judge and LiDAR geometry

The host judges every candidate that the agent hands off in Stage B. The host check in `harpor.agent.validate` gives each candidate a report, and that report decides the outcome of a round. Three modules help the host check. `harpor.agent.surface` measures how much of the original surface a candidate keeps. `harpor.agent.wheels` measures the wheels of an articulated object. `harpor.agent.lidar_geometry` scores a candidate against measured Light Detection and Ranging (LiDAR) returns.

In an articulation, the judge of `harpor.agent.physics_review` adds a verdict of the job's vision-language model (VLM) on rendered physics frames. The agent's helper `lidar_sculpt` edits a mesh from the LiDAR evidence, and the host check verifies each edit. The parts stage gives the requirements, and the lidar stage and selection give the measured returns. The VoMP material predictor of the chapter "Physical properties and simulation models" gives the judge its materials. The rounds, the candidate store and the delivery to the physics stage belong to the chapter "Stage B: the agent session".

## Paths, environments and callers

In this chapter, J is the job folder and S is the agent session folder `J/agent/s`. `S/control` is the host's side of the session, and `S/work` is the agent's side. The agent's containers mount `S/work` as `/work`. Of `S/control`, the helpers' Blender container sees only `S/control/staging` and, read-only, `S/control/exports`. This chapter writes "frame W" and "frame S" for the coordinate frames of the chapter "Coordinate frames and shared helpers". Every candidate is a GL Transmission Format (glTF) binary file (GLB).

The host modules run in the host's Python environment `envs/sam3d`. They import numpy, scipy and trimesh only when they run. The Multi-Joint dynamics with Contact (MuJoCo) steps run in a subprocess, the Python of `envs/mujoco` that the variable `HARPOR_MUJOCO` names. The sculpt helper runs inside the agent's own container, in Blender 5.2 and its bundled Python.

| Component | Runs in | Caller | When |
|---|---|---|---|
| `validate.check` | host | `controller.check_round`, `controller.check_checkpoints`, `tools.simulate` | after each build or repair, and at each `simulate` |
| `surface.compare` | host | `validate.check`, `controller.run_session` | in each host check, and once for the delivered GLB |
| `surface.large_image` | host | `controller.check_glb` | in the validity test of each handed-off GLB |
| `lidar_geometry.freeze` | host | `controller.prepare_session` | once per session |
| `lidar_geometry.baseline` | host | `controller.make_previews` | once, before the clock starts |
| `lidar_geometry.review_outputs` | host | `tools.review` | at each `review` |
| `lidar_geometry.evaluate` | host | `validate.check` | in each host check |
| `lidar_sculpt` | agent's container | the agent | when the agent edits a target region |
| `wheels.check` | host | `validate.wheel_check` | in each articulation check |
| `physics_review.prepare` | host | `agent_step.run` | once per articulation session |
| `physics_review.check`, `apply` | host | `controller.check_round` | after each build or repair of an articulation |
| `harpor.physics.sim_check` | `envs/mujoco` | `validate.run_sim` | in each articulation check with a hinge or slide |
| `harpor.physics.supervise` | `envs/mujoco` | `physics_review.check` | in each judgment |

## The host check

### Callers and time limits

The function `validate.check(glb, control, original, timeout=600.0, pin_ranges=False)` returns the report of the GLB at `glb`. `control` is `S/control`, and `original` is `S/original.glb`, the host's copy of the session's input mesh. Three callers use the function.

1. `controller.check_round` runs the host check after each build or repair round, on the stored copy `S/control/candidates/vNN/candidate.glb`. The controller does not store an unchanged pick of an articulation, so its check reads `S/original.glb`. The time limit is `HOST_CHECK_TIMEOUT_S`, 600 s, and an articulation passes `pin_ranges=True`.
2. `controller.check_checkpoints` runs only when the round's finish is demonstrably worse on the LiDAR evidence. It examines the round's checkpoints, newest first, until one is not worse. These checks do not pin ranges, and the judge does not run on them.
3. `tools.simulate`, the agent's `simulate` helper of an articulation, examines the host's copy of a new export, `S/control/exports/NNN.glb`. Its time limit is `SIMULATE_TIMEOUT_S` (270 s) less the export's time, and at least `SIMULATE_MIN_S` (30 s). It never pins ranges.

The time limit bounds only the clearance search and the MuJoCo run. The surface comparison, the wheel check and the LiDAR evaluation have no limit of their own. The function raises `OSError` when `glb` is not a regular file. In `check_round`, the controller's `_host_step` turns any exception into a `validation_error` of the round. In `simulate`, an `OSError` or `ValueError` ends the helper with "simulate NNN failed after X s".

### Reading, hashing and caching the candidate

The check reads the candidate once with `tools.read_file`, which opens the file with `O_NOFOLLOW`. A final symbolic link, a named pipe, a device or a file over 2 GiB (`tools.MAX_READ_BYTES`) raises `OSError`. The check hashes the bytes with sha256. Its folder is `S/control/validate/<sha16>/`, named by the first 16 hexadecimal characters of the hash.

The session's mode is `S/control/manifest.json` key `mode`, and a session without that key is a refinement. The check also reads `S/control/ranges.json` (an empty map without it) and `S/control/lidar/manifest.json`. It then builds the cache key below.

| Key field | Value | Present |
|---|---|---|
| `version` | `VERSION`, 8 | always |
| `glb` | sha256 of the candidate's bytes | always |
| `original` | sha256 of `S/original.glb` | with a LiDAR manifest |
| `lidar` | the evidence key of the LiDAR manifest | with a LiDAR manifest |
| `lidar_mode` | the manifest's mode record, requested and effective | with a LiDAR manifest |

A cached `report.json` is a hit when its `sha256` equals the hash and its `key` equals the key. An articulation's cached report must also pass `floors_hold`. That function recomputes, per clearance record, the larger of the joint's limit span and the span of its `ranges.json` entry. The value must equal the record's `widest`. So a new, wider entry of `ranges.json` makes a cached report stale.

On a miss, the check deletes the folder, creates it again and writes the bytes to `candidate.glb`. Every later step reads only this copy. The agent is alive during `simulate`, so a GLB that the agent swaps after the read changes nothing. The check runs the steps of the mode, adds the LiDAR entry and computes the findings. It records `seconds`, the wall time of the check.

The report goes to `report.json` only when no step failed. `failed(report)` is true when `errors` is not empty, when the surface or MuJoCo report holds `error`, or when the LiDAR status is `error`. A fault of the wheel check is not a failed step, so the check caches such a report. After a hit or a miss, an articulation check with `pin_ranges` pins the ranges. The function returns the report with `cached`, which says whether the report came from the cache.

### The refinement steps

A refinement report holds `version`, `sha256`, `key`, `surface`, `errors`, `lidar` (with a LiDAR manifest), `findings`, `scope`, `outcome`, `seconds` and `cached`. Three steps fill it, in this order.

1. `surface.compare(copy, original)` gives `surface` (see "The surface comparison").
2. With a LiDAR manifest, `lidar_geometry.evaluate(copy, control, original)` gives `lidar`.
3. `checks(report)` gives the findings, and `scope` and `outcome` follow from them.

The surface findings never count, and `errors` stays empty in a refinement. So only a counting LiDAR finding can fail a refinement check.

### The articulation steps

`run(folder, sha, original, ranges, deadline)` runs the articulation steps on `folder/candidate.glb`. The deadline is the start of the check plus `timeout`. The steps run in this order.

1. The surface comparison runs on every candidate.
2. `align.read_glb` reads the copy, and `harpor.parts.joints` reads its joints, mesh nodes and holders. A failure sets `problems` to "the joints cannot be read" with the error. The check skips MuJoCo with "the joints are not a valid tree", and the steps end.
3. `problems(joints, links)` lists the problems of `joints.validate`. Without any, a joint whose `frame` is not W adds "the joints must be in frame W, as set_joint stores them".
4. `align.safe_links(links)` tests that the link names are unique file names, because `harpor.physics.mjcf` makes files and Extensible Markup Language (XML) of them. Its error message goes to `bad_names`.
5. With problems, the check skips MuJoCo with "the joints are not a valid tree in frame W", and the steps end. The clearance search and the wheel check do not run.
6. `tools.carriers` maps each link to the link whose motion it has, when the GLB has joints.
7. `tools.link_meshes` loads the check's own link meshes. A load failure leaves them out, and the clearance step then reports the same fault.
8. The wheel check measures the wheels (see "The wheel check").
9. The clearance search sweeps every hinge and slide.
10. MuJoCo runs each hinge and slide over its achieved interval.

Steps 6, 9 and 10 run through `_step`. An exception there goes to `errors` as `<step>: <type>: <message>` and becomes a `validation_error`. When the clearance search runs out of time, `sim` is `{code: sim_timeout, error: "the clearance search ran past the check's time"}`, and the steps end. The check skips MuJoCo with "the link names are not file names" when `bad_names` holds a message. It skips MuJoCo with "no hinge or slide" when no joint moves. A failure of the MuJoCo step gives "the simulation step failed".

An articulation report holds `version`, `sha256`, `links`, `joints`, `problems`, `bad_names`, `surface`, `carriers`, `clearance`, `sim`, `errors` and, when measured, `wheels`. The check adds `key`, `lidar`, the output of `assess` (`records`, `findings`, `scope` and `outcome`), `seconds` and `cached`.

### The link meshes and the penetration test

The chapter "The agent's helper commands and Blender scripts" describes `tools.link_meshes` and `tools.penetration`. The link meshes are the check's own copies, one closed mesh per mesh node in frame W. In them, each hole whose rim spans at most `tools.MAX_HOLE` (0.2) of the link's diagonal has a lid. The owner chose 0.2 on 2026-11-26, because a reconstructed dumpster of 2.7 m had a 28 cm hole, and a real opening is larger.

`tools.penetration` samples 2,000 surface points per moving link: the joint's child and the links that it carries. A link's tolerance is 0.005 of the object's diagonal, and at most 0.25 of the link's thinnest oriented-box extent. For each state and other link, `by_link` gives `deep`, the samples deeper than the tolerance inside that link. It also gives `depth`, the largest depth of a sample inside.

### The clearance search

`clearances` runs the search for every joint that is not fixed. It first verifies that the mesh nodes load as the same link names, else it raises `ValueError`. The reference `[l0, h0]` of a joint is its own limits. So a repair can narrow, widen or turn around a range, and the search examines the range as it is now. The search of one joint has these steps.

1. Past the deadline, the search raises `OutOfTime`.
2. The penetration test runs at rest, with every joint at 0.
3. The moving links form the group.
4. `neighbors` lists the links that the group is joined to: the joint's parent and every link fixed to the parent. The neighbors also include each link whose moving joint hangs on the group, with the links fixed to that link. MuJoCo ignores contact between a body and its parent too.
5. A neighbor is **fused** when at most `MAX_REST_SHARE` (0.05) of the group's samples lie deeper than its tolerance inside it at rest. A wheel overlaps the fork that the reconstruction fused it with in this way. The owner chose 0.05 on 2026-11-26, after the dumpster's casters.
6. Each neighbor gets an allowed depth: its depth at rest plus its tolerance.
7. `widest` is the larger of `h0 - l0` and the span of the joint's entry in `ranges.json`.
8. The **floor** is the larger of `MIN_SHARE` (0.2) times `widest` and a minimum. The minimum is `MIN_HINGE` (10 degrees) for a hinge and the global tolerance for a slide.
9. At rest, every link that is not fused blocks on one sample deeper than its tolerance. Such a block is the record's `rest`.
10. `open` lists the other links that are not watertight after the lids.
11. A `rest` block or an `open` link ends the search.
12. For n = 0, 1 and 2, the search sweeps the interval `[l0, h0] (2/3)^n`. The search tries a reduced interval (n above 0) only while its span is at least the floor.
13. The first interval without a blocked state is `achieved`, and its n is `reductions`.

The sweep of `[lo, hi]` comes from `directions`. It takes `STEPS` (4) states from rest toward `hi`, at a quarter, a half, three quarters and all of `hi`. It then takes 4 states toward `lo` in the same way. An end at 0 gives no states. Each state moves only this joint, with every other joint at 0 (`tools.sweep_poses`).

`blocked` finds the first blocked state of a sweep. A link that is not a neighbor blocks a state with one sample deeper than its tolerance. A neighbor blocks a state when one sample lies deeper inside it than its allowed depth. A neighbor also blocks a state when more than 0.05 of the samples lie deeper than its tolerance. So a door that swings into its frame is still blocked. The block records `q`, `inside_share` (4 digits), `max_depth` and `worst_other_link`.

| Field | Content |
|---|---|
| `type`, `limits` | the joint's type and its `[lower, upper]` |
| `reference` | `[l0, h0]`, the limits at this check |
| `widest`, `floor` | the widest span that the floor rests on, and the floor |
| `tolerance` | the global penetration tolerance in meters |
| `rest`, `open` | the block at rest or null, and the open links |
| `neighbors`, `rest_overlap` | the neighbor names, and the depths of the fused overlaps |
| `tests` | one entry per sweep: `n`, `interval` and `blocked` |
| `achieved`, `reductions` | the first clear interval and its n, or null |

### Pinned ranges

`S/control/ranges.json` keeps, per joint, the widest interval that the joint had at a round's end. Its key is the link name, a vertical bar and the joint type, as in the example below. Only the check at a round's end writes entries. So a draft that `simulate` examines sets no entry, and a joint whose type changes gets an entry of its own.

```
{"door|revolute": [0.0, 1.5]}
```

`pin` writes each clearance record's `reference` when the key is new or the reference is wider than the entry. The entries set only the floor of a later, narrower range. So an agent cannot shrink a range to nothing to pass a test.

### Clearance findings

`clearance_finding` turns a clearance record into at most one finding. The tests run in the order of the table. The unit is rad for a hinge and m for a slide.

| Code | When | Measured, expected |
|---|---|---|
| `rest_collision` | a block at rest | `inside_share` of the block, 0.0 |
| `clearance_missing` | an open link | the open links, `[]` |
| `axis_blocked` | no interval passed | the last interval tried, the reference |
| `range_blocked` | an interval passed after a reduction | the achieved interval, the reference |
| `range_short` | the achieved span is under the floor | the span, the floor |

The text of `clearance_missing` names up to 8 links. It says that the check closes holes up to 20% of a part's size itself. So these links have a larger hole or edges in three or more faces, and the agent must close them. The text of `range_blocked` names the first blocked state and asks the agent to narrow the range. The text of `range_short` gives the widest range, and the 10 degrees or the slide's tolerance.

### The MuJoCo run

`run_sim` runs `harpor.physics.sim_check` on the copy. `sim_check` executes each joint over its interval with a fixed base, zero gravity and no floor, and it reports tracking and stability findings. The chapter "Physical properties and simulation models" describes its internals. `run_sim` has these steps.

1. `run_sim` splits `HARPOR_MUJOCO` like a shell command. A split error gives `sim_unavailable` with "HARPOR_MUJOCO cannot be split like a shell". An empty value gives `sim_unavailable` with the message that the variable is not set.
2. `model.glb` is the copy with its joints marked with frame S, though they keep frame W's numbers (`joints.transform` with the identity). Up does not matter, because the model has no gravity.
3. `intervals.json` holds `{link: [lower, upper]}` of each achieved interval. A joint without an achieved interval does not run.
4. Without time left, the step returns `sim_timeout` with "the other checks used all of the check's time".
5. When the judge is set up, `physics_review.simulation_summary` writes the VoMP materials, moved onto these links, to `properties/summary.json`. The command then gets `--summary` with that file.
6. `tools._run` runs the command in its own process group, with the remaining time as its timeout and `sim.log` as its log.

```
$HARPOR_MUJOCO -m harpor.physics.sim_check \
    --glb S/control/validate/<sha16>/model.glb \
    --out S/control/validate/<sha16>/sim --asset-sha <sha256> \
    --intervals S/control/validate/<sha16>/intervals.json \
    [--summary S/control/validate/<sha16>/properties/summary.json]
```

The subprocess runs from the repository with `PYTHONPATH` set to the repository and `PYTHONSAFEPATH=1`. `HARPOR_HULL_CACHE` is `S/control/hulls`, which the judge shares, so the subprocess does not decompose an unchanged part again. A timeout kills the whole group and gives `sim_timeout` with "MuJoCo ran past the N s left of the check". A command that does not start gives `sim_unavailable` with "HARPOR_MUJOCO does not start". A nonzero exit or a missing report gives `sim_unavailable` with "HARPOR_MUJOCO exited with N without a report".

A report with `error` gives `sim_unavailable` when the error starts with `ModuleNotFoundError` or `ImportError`, and `compile_error` otherwise. Every other report is the report of `sim_check`. It holds `asset_sha256`, `joints` (one entry per joint with its `states`) and `findings` (`tracking` and `unstable`). `--asset-sha` is the candidate's hash, not the hash of `model.glb`, so the states name the asset that they came from.

### The LiDAR entry

With `S/control/lidar/manifest.json` present, the check adds `lidar`, the output of `lidar_geometry.evaluate`. A session whose evidence is off or unavailable gets `{status: unavailable, mode, reason, findings: []}`. In an articulation, the LiDAR scorer sees every link at rest, because the scorer loads the mesh nodes as stored. "The host's acceptance check" below describes the evaluation.

### Findings

A **finding** is a JSON object `{code, requirement, link, measured, expected, why}`. A LiDAR finding and a `wheel_gap` finding also hold `counts`. `checks(report)` collects the findings of a report's steps in this order.

1. `invalid_joints`, with the number of problems and the first three problems in `why`.
2. `bad_link_name`.
3. `surface_error`, then each surface finding.
4. Each clearance finding.
5. The MuJoCo error with its code (`compile_error` by default), then each `sim_check` finding.
6. Each wheel finding.
7. Each LiDAR finding.
8. One `validation_error` per entry of `errors`.

`counts(f)` decides whether a finding takes part in the outcome. A code that starts with `surface_` never counts. Every other finding counts unless its `counts` field is false. A finding that does not count is **report only**. The **scope** of a counting code is local (a repair can fix it), structural (the plan must change) or none (no agent action can help). `SCOPE` gives the scopes after the paper's Section A.3, and a code outside `SCOPE` is local.

An **inconclusive** code means that the test could not be done. The table lists every code.

| Code | Producer | Scope | Counts | Inconclusive |
|---|---|---|---|---|
| `no_candidate`, `not_finished` | round report | local | yes | no |
| `validation_error` | a host step that raised | local | yes | yes |
| `invalid_joints` | joints | structural | yes | no |
| `bad_link_name` | link names | local | yes | no |
| `surface_error`, `surface_deleted`, `surface_uv` | surface | report only | never | no |
| `surface_material`, `surface_flipped`, `surface_identity` | surface | report only | never | no |
| `surface_assignment` | requirement | report only | never | no |
| `rest_collision`, `axis_blocked` | clearance | structural | yes | no |
| `clearance_missing` | clearance | local | yes | yes |
| `range_blocked` | clearance | local | yes | no |
| `range_short` | clearance or requirement | local | yes | no |
| `sim_timeout` | clearance or MuJoCo | local | yes | yes |
| `compile_error` | MuJoCo | local | yes | yes |
| `sim_unavailable` | MuJoCo | none | yes | yes |
| `tracking`, `unstable` | `sim_check` | local | yes | no |
| `link_missing`, `joint_type_mismatch`, `parent_mismatch` | requirement | structural | yes | no |
| `part_missing`, `joint_missing` | requirement | local | yes | no |
| `wheel_axis_tilted`, `wheel_off_centre` | wheels | local | yes | no |
| `wheel_extra_surface`, `wheel_surface_elsewhere` | wheels | local | yes | no |
| `wheel_gap` | wheels | report only | no | no |
| `lidar_target`, `lidar_regression` | LiDAR | local | in sculpt mode | no |
| `lidar_error` | LiDAR | local | yes, in any mode | no |
| `lidar_coverage`, `lidar_alignment` | LiDAR | report only | no | no |
| `physics_implausible` | judge | local | yes | no |
| `physics_unassessed` | judge | none | yes | yes |

`SCOPE` also lists `binding_mismatch` as local, but no code in the repository produces it.

### Requirements and records

An articulation's requirements are the host's copy of the parts stage's record, `S/control/parts.json`, key `requirements`. The chapter "Articulated objects" describes them. `link_of(r)` gives the link of a requirement. A found part (status `found`) has its `part`. A part that the split did not find (status `not_found`) has its `reserve`, the link name that the agent can create with `add_part`. Without either, the requirement has no link.

`assess(requirements, report)` first gives each finding of `checks` the requirement whose link is the finding's link. It then builds one **record** per requirement.

| Field | Content |
|---|---|
| `requirement` | the requirement's `id` |
| `target` | `[link]`, or `[]` without a link |
| `kind`, `joint`, `text`, `action` | copied from the requirement |
| `required` | the requirement's `required`, true by default |
| `initial_state` | the requirement's `scope.start` |
| `measured` | joint type, `reference`, `achieved`, `reductions`, `reduced` and the trajectory's `states` |
| `findings` | the requirement's own findings and the findings of its link |
| `outcome` | `unassessed`, `pass`, `fail` or `inconclusive` |

`requirement_findings` adds the requirement's own findings. Each of the first four codes below is the only finding when it applies.

- `link_missing`: a found part's link is not a mesh node.
- `part_missing`: a reserved link is not a mesh node yet. The text asks the agent to cut the part with `add_part --name <reserve>`. The code is local, so the next round is a repair.
- `joint_missing`: the link has no joint, and the text asks for `set_joint`.
- `joint_type_mismatch`: the joint's type differs from the requirement's. A requirement joint `unknown` accepts a hinge or a slide.
- `parent_mismatch`: the joint's parent does not move with the requirement's parent. `parents` lists every link of a parent part with several copies, and a joint on any of them passes. The test ignores parents that are not links.
- `range_short`: the achieved span is under the reduced floor (below).
- `surface_assignment`: the link keeps less than `KEPT` (0.5) of its own native area. A new link has no native area and never gets this code. The code starts with `surface_`, so it is report only.

A span target is graded. The target is the requirement's `test.min_span` in radians, the part list's estimate of the part's full travel. Only a revolute part has one. `reduced` returns nothing when the achieved span plus `SPAN_TOL` (5 degrees) reaches the target, so +-3.14 rad meets a full turn of 6.283 rad. Otherwise `reduced` returns the span, the target, the share and a floor. The floor is the larger of 0.2 of the target and 10 degrees.

A span at or above that floor meets the requirement as **reduced**, and the record keeps `reduced`. A span under the floor is `range_short`. The **trajectory** of a requirement is the list of states of its link in the MuJoCo report. A trajectory counts only when the report's `asset_sha256` equals the candidate's hash.

A record without a link stays `unassessed` without findings. So does a record that is not required and whose link is gone. Every other record gets `outcome(findings, evidence)`, where the evidence is a trajectory of at least `MIN_STATES` (3) states (paper Section A.6). A requirement that is not required keeps its own findings in its record, but they do not join the report's findings. So the check asks nothing more of an agent that joins a fragment to its part.

### Outcome and scope

`outcome(findings, evidence)` uses only the counting findings. Without `evidence`, a refinement's outcome is `fail` with a counting finding and `pass` otherwise. A record's outcome is `fail` with a counting finding whose code is not inconclusive. It is `pass` with a trajectory and no counting finding. In every other case it is `inconclusive`.

`scope(findings)` also uses only the counting findings. It is `none` when `sim_unavailable` is among them, because no repair can be verified. Otherwise it is `structural` with a structural code, else `local` with a local code, else `none`.

The outcome of `assess` is `pass` when three conditions hold. Every required record with a link passes. No counting LiDAR finding is open. No counting finding is structural. The agent's verdict is not part of this outcome, and a local finding on a link without a requirement does not decide it.

### The round report

`round_report(control, report, pick, errors)` makes the report of a build or repair round. `controller.check_round` calls it with the check's report, the round's pick and the errors of the host steps. Without a report, it starts from a stub with `outcome` `fail` and `sha256` null. In an articulation, the stub gives every requirement an unassessed record.

The round report adds one `validation_error` per host error. It adds `no_candidate` when the pick is missing or is `fallback_original`. Otherwise it adds `not_finished` when the pick's verdict is not a finishing verdict of the mode (`FINISHED`). A refinement finishes with `complete` or `unchanged`, and an articulation only with `articulated`. So `needs_review`, an articulation's `unchanged`, and a checkpoint or export taken without `finish` give `not_finished`.

The text of `not_finished` says how the round handed off its pick, with the agent's reason when the pick is not an export. It ends with "the other findings are open" when another finding counts. Otherwise it says that the checks passed, and that the agent must review with `review` or `review_articulation` and finish. The round's outcome is `pass` only when the check's outcome is `pass` and the round report added nothing.

The round report computes the scope again over all findings. `controller.next_round` reads the outcome and the scope to choose the next round. The findings reach `result.json` with only their code, requirement, link, measured and expected values. They also reach `S/control/evidence.json`, which the web app publishes as `J/agent/evidence.json`.

### Labels, ranks and the feedback

`label(f)` is the scope of a counting finding, or "report only" for a finding that does not count. `ranked(findings)` sorts the findings by label in the order of `LABELS`: structural, local, none, report only. The sort is stable, so each label keeps its own order. `controller.review_note` takes the ranked counting findings for the limitations of a candidate delivered as `needs_review`.

`feedback(report)` turns a round report into text for the next agent's prompt, through `prompts.round_prompt` in `controller.run_rounds`. The full report goes to `S/work/evidence/round_NN.json` and into the stored candidate's `report.json`. The text has this form.

```
candidate sha256 <sha12>: outcome <outcome>, scope <scope>
findings (<n>), structural first, report-only ones last:
- <label> <code>, requirement <id>, link <link>: measured <m>, expected <e>; <why>
requirements:
- <id> <text>, link <link>, <kind> <joint>[, not required]: <outcome>; measured <m>
surface that is gone, boxes in W (compare with original/original.glb):
- min <xyz>, max <xyz>, share <s>
lidar (<mode>): <status>, <k> of <n> host-verifiable targets resolved; ...
- <id> <status>: gain <g>, coverage <c>
```

Without a report of a candidate, the first line starts with "no candidate checked". Without findings, the second line is "findings: none". The requirement and link appear only when one of them is set. The requirement lines appear only in an articulation. The surface lines list the surface report's `lost_regions`, and the LiDAR lines appear only when the LiDAR entry has regions.

`_json` writes every value as JSON with sorted keys. It rounds floats to 4 significant digits and first cuts every string to `MAX_TEXT` (300) characters. `json.dumps` keeps the text ASCII. So requirement texts, link names and reasons, which can come from the photo or the agent, appear only as quoted JSON. `_cap` keeps the lines that fit in `MAX_FEEDBACK` (6,000) characters less 80, then adds "... and N more lines, all in the report". The same report always gives the same text.

The `simulate` helper prints a short form of the same report. It prints the outcome and the scope, up to 8 requirement rows (`tools.MAX_SIMULATE_ROWS`) and one surface row. It then prints up to 6 ranked findings with their labels (`tools.MAX_SIMULATE_FINDINGS`).

### Files of the host check

| Path | Content |
|---|---|
| `S/control/validate/<sha16>/candidate.glb` | the host's copy of the candidate |
| `S/control/validate/<sha16>/report.json` | the cached report, absent after a failed step |
| `S/control/validate/<sha16>/model.glb` | the copy with joints marked with frame S |
| `S/control/validate/<sha16>/intervals.json` | `{link: [lower, upper]}` of the achieved intervals |
| `S/control/validate/<sha16>/sim/` | the output folder of `sim_check`, with `report.json` |
| `S/control/validate/<sha16>/sim.log` | the output of the MuJoCo subprocess |
| `S/control/validate/<sha16>/properties/` | the materials on the links, with the judge set up |
| `S/control/ranges.json` | the pinned widest interval per link and joint type |
| `S/control/hulls/` | the convex decomposition cache, shared with the judge |

## The surface comparison

`surface.compare(glb, original)` measures how much of the original's surface a candidate keeps. It is the source map rho of the paper's Sections 3.2 and A.2. The host check calls it in every check. `controller.run_session` calls it once more for the delivered GLB, for the `surface` entry of `result.json`. The function never raises. Any failure gives `{"error": ...}`, which the host check reports as `surface_error`.

### Reading and native area

`read_surface` reads each GLB with `harpor.physics.mjcf.load_s(by_link=True)`. Every GLB of a session is in frame W with glTF axes and in the same units, so their numbers compare one to one. `read_surface` leaves out primitives without faces and joins the rest into one `Surface`. That object holds the vertices, the faces, the texture coordinates (UVs), the primitive of each face, and the link and material of each primitive.

A primitive without UVs, or whose UVs are all one point, gets not-a-number (NaN) UVs. Blender's join gives an object without UVs a UV of 0 at every corner, so such a primitive has no usable UVs. `large_image` reads each image's size from its header, because trimesh opens images without decoding them. An image over `MAX_IMAGE_PIXELS` (8192 × 8192) fails the comparison with "its <image> is WxH pixels, over 67,108,864". `controller.check_glb` refuses such a GLB too, because a small GLB can hold such an image.

D is the diagonal of the box around the original's face vertices. A face with a UV area under `CAP_UV_AREA` (1e-12 of the UV square) is a cap. `harpor.agent.blender.split_parts` gives every corner of a cap one UV, so caps are the faces of a cut. The comparison leaves caps out of every share and of the native area, which keeps a drawer's cavity legal. A face without UVs is native, so a GLB without UVs has no caps. An original without faces, or without native area, fails the comparison.

### Matching vertices and faces

The original's vertices merge where their positions are the same numbers, so the copies of a vertex on a UV seam become one. The merged vertices go into a k-dimensional tree (KD-tree). Each candidate vertex maps to the merged vertex within `VERTEX_TOL` (1e-5) D, or to none. A candidate face matches an original face on the same three merged vertices, compared as sorted identifiers. A face with a repeated vertex matches nothing.

The match prefers a candidate face that winds the same way. The winding is the parity of the permutation that sorts a face's three identifiers. An original face whose only match winds the other way is **flipped**. Unlike quantized positions, this rule cannot move a vertex across a bin edge after a float round trip through Blender.

### Near-surface probes

An unmatched native face can still lie on the candidate's surface, after a cut or a remesh. The comparison samples the candidate's surface at `SAMPLES` (4) points per (`NEAR` D)^2, with `NEAR` = 0.005. The sample has at least 1,000 and at most 2,000,000 points, and it uses seed 0. The face's **probes** are its centroid and its three edge midpoints.

The face is **modified** when two tests pass. Each edge midpoint lies within `NEAR` D of a sample. One of the `NEIGHBOURS` (16) samples nearest the centroid lies within that distance, on a candidate face whose normal points the same way. The facing rule keeps the back of a panel thinner than `NEAR` D from standing in for its deleted front. On such a panel both sides interleave, and all 16 samples lie on the back with odds of 2^-16.

The face's **counterpart** is the candidate face of the nearest such sample. Every other unmatched native face is **deleted**.

### UV and material changes

A matched face has changed its UVs when a corner moved by more than `UV_TOL` (1e-4). The test compares the corners in the order of their merged identifiers. A candidate face without UVs, where the original has them, has changed its UVs. A near face shows only lost UVs, because its corners are not the original's.

Materials compare per pair of an original primitive and a candidate primitive among the faces and their counterparts. Two materials differ in these cases.

- Only one of them exists.
- A factor differs by more than `FACTOR_TOL` (`6/255`), with glTF's defaults for a missing factor.
- An image of `baseColorTexture`, `normalTexture` or `metallicRoughnessTexture` exists in only one of them, changed its size or differs in a tile.

`tile_difference` cuts two decoded images of one size into a `TILES` × `TILES` grid of 16 × 16 tiles. An image under 16 pixels across gets fewer tiles. The function takes the mean absolute difference per channel in each tile, on a scale of 255. An image differs when the largest tile value is above `IMAGE_TOL` (6.0).

The docstring gives values measured on an office chair's texture. Joint Photographic Experts Group (JPEG) quality 95, 90 and 75 gives 1.38, 1.92 and 2.68. A blur gives 30.1, an 8× downscale 12.5, and a patch of 2% of the image in its mean colour 18.9. So a renamed or re-encoded image is the same image. The report's `materials` lists each differing pair with the two material names, the reasons and the native share.

### Shares

The shares are fractions of the native area, rounded to 5 digits.

| Share | Faces |
|---|---|
| `retained` | matched, with UVs, and no UV, material or winding change |
| `modified` | matched with a change, and every near face |
| `uv_changed`, `material_changed`, `flipped` | the faces with that change |
| `deleted` | unmatched native faces that are not near |
| `unresolved` | matched faces without UVs in the original and no other change |
| `added` | candidate faces that match no original face |
| `present` | 1 minus `deleted` |

Added faces never block, whatever their material, because the prompts ask for cavities and trays, and a tray can be its own link. On a split office chair, the comparison judged a 1.2% cut fully present and reported a deleted 2.97% patch as 2.76%.

### Links and lost regions

`links` gives, per link of the original, its `native` area and its `kept` area. A native face counts as kept when its matched face or counterpart lies in the candidate's link of the same name. A rigid original has one link `mesh` or the node names. The requirement code `surface_assignment` reads this map.

`lost_regions` gives up to `REGIONS` (5) boxes in frame W around the largest connected sets of deleted faces. Two deleted faces connect when they share a merged vertex. Each box has `min`, `max` (4 decimals) and `share`, largest first. The feedback lists these boxes, so the next agent can find the surface that is gone.

### Surface findings

| Code | Condition | Expected text |
|---|---|---|
| `surface_identity` | `present` under 0.5 (`IDENTITY`) | at least 0.5 |
| `surface_deleted` | `deleted` above 0.02 | at most 0.02 |
| `surface_uv` | `uv_changed` above 0.01 | at most 0.01 |
| `surface_material` | `material_changed` above 0.01 | at most 0.01 |
| `surface_flipped` | `flipped` above 0.01 | at most 0.01 |

The limits come from reasoning, not from paired data. So the surface findings are report only, and they decide nothing. The report holds `diagonal`, `native_area`, `caps_area`, `shares`, `links`, `lost_regions`, `materials`, `findings` and `seconds`.

## LiDAR geometry evidence

A job with LiDAR keeps each view's measured returns. The agent can use them to repair a local shape error, such as a bowed panel. `harpor.agent.lidar_geometry` is the host side. It freezes the evidence, scores meshes, builds repair regions and decides whether a candidate improved. The design is in `docs/lidar_sculpting_plan.md`, and the chapter "Metric scale from LiDAR" describes how the lidar stage measures the returns.

### Modes, profiles and settings

The mode is `off`, `inspect` or `sculpt`, and `DEFAULT_MODE` is `inspect` for a job record without the field `lidar_geometry`. In `inspect`, the agent gets overlays and a region summary, and every LiDAR finding except `lidar_error` is informational. In `sculpt`, the agent also gets the `lidar_sculpt` helper, and the host's acceptance check decides which candidate the host delivers. `effective_mode(requested, available, calibrated)` gives the mode that runs: `off` when asked, `unavailable` without evidence, and `sculpt` only with a calibrated profile, else `inspect`.

`settings(kind, profile)` takes the profile's name, or the source kind without a profile. A name in `PROFILES` is calibrated, and any other name gets the nominal tolerances of `NOMINAL`. Every settings record also holds `profile`, `calibrated` and `version`.

| Setting | Value | Meaning |
|---|---|---|
| `min_views` | 2 | distinct fitting groups that must see a region's displacement |
| `min_verify_views` | 1 | reserved groups that must observe a region for acceptance |
| `min_samples` | 25 | rays of one group or view on a region |
| `grazing_deg` | 75 degrees | rays this far or farther from a face's normal are not scored |
| `coverage_tol` | 0.02 | share of a region's reserved hits that a candidate can lose |
| `silhouette_tol` | 0.01 | mask intersection over union that a view can lose |
| `max_displacement_m` | 0.05 m | the most that a sculpt pass can move a vertex |
| `sample_cap` | 3,000 | rays per view at most |
| `sample_grid_px` | 6 px | the cell size of the balanced sample |
| `miss_error_rel` | 0.25 | a miss counts as this share of the original's diagonal |
| `crease_deg` | 35 degrees | faces at a sharper angle are different surfaces |
| `region_min_share` | 0.005 | surfaces and regions under this share of the area are left out |
| `pose_tol_deg`, `pose_tol_rel` | 2 degrees, 0.02 | two views this close are one viewpoint |
| `silhouette_px` | 256 px | the long side of the silhouettes |
| `correspondences` | 1,500 | fitting correspondences per region in a review |

A profile sets three more values, all in meters. `range_tol_m` is the range repeatability: a gain or a loss inside it is a tie. `endpoint_tol_m` is the distance at which two views' endpoints disagree. `legend_m` is the end of the overlay's colour scale.

| Profile | `range_tol_m` | `endpoint_tol_m` | `legend_m` | Calibrated |
|---|---|---|---|---|
| `synthetic` | 0.002 | 0.004 | 0.02 | yes |
| `livox` | 0.010 | 0.025 | 0.05 | yes |
| `rosbag`, nominal | 0.03 | 0.05 | 0.08 | no |
| `stray`, nominal | 0.02 | 0.03 | 0.06 | no |
| any other kind | 0.03 | 0.05 | 0.08 | no |

The `synthetic` profile holds the fixture tolerances of the tests. The `livox` values come from a measurement of 2026-11-22 on the box, cage and pallet bags. The range scatter of 278,805 returns about 173 fitted planes was 10.5 mm, as 1.4826 times the median absolute deviation (MAD). Of those returns, 95% lay within 25 mm. That measurement did not cover pose and mask variability.

The lidar stage's `sensor_profile` gives `livox` to a rosbag whose topic, frame or message type names Livox or `CustomMsg`. So such a job can run `sculpt`.

### Per-return flags

Each return has flags from `harpor.webapp.lidar.write_geometry`. A return is **eligible** when it has `IN_MASK` and none of the blocking flags.

| Flag | Bit | Blocking |
|---|---|---|
| `IN_MASK` | 1 | no, required |
| `BOUNDARY` | 2 | yes |
| `MIXED` | 4 | yes |
| `CONF_MISSING` | 8 | no |
| `CONF_LOW` | 16 | yes |
| `EXCLUDED` | 32 | yes |
| `OFFSET` | 64 | no |
| `HIDDEN` | 128 | yes |

### Freezing the evidence

`controller.prepare_session` calls `freeze(root, cams, lidar)` once per session, with the session's views as `cams`. `lidar` is the request of `harpor.webapp.agent_step.geometry_request`, with `requested`, `index` (the path of `J/run/lidar/geometry/index.json`, or null), `reason` and `profile`. The function returns the manifest, and the prompt gets `prompts.lidar_text` of the effective mode.

A requested `off`, or a missing index, gives a manifest with status `unavailable`. Its reason is the request's reason, or "no LiDAR geometry index for this run". Otherwise each view of the index must pass four tests.

1. The view's status must be `available`, else its reason or "no measured XYZ for this view".
2. Its index must be a view of this session.
3. Its file must match the index's sha256.
4. The arrays `xyz`, `origin`, `pixel`, `row` and `flags` must have one row per return.

The manifest lists a view that fails with its reason, and the other views go on. Without a good view, the reason is "no selected view has usable LiDAR returns". For a good view, each endpoint and the sensor origin move from camera meters into frame W.

```
origin_W = inverse(w2c) origin_c
end_W    = inverse(w2c) xyz_c
```

`w2c` is the final view-relative camera of `run/cameras.json`. The returns are already in meters, and selection already scaled the camera translations of Depth Anything 3 (DA3). So no metric scale, no fitted object pose and no second glTF axis conversion apply. Blender's stock glTF importer gives world coordinates equal to frame W, so the same numbers hold in Blender. A return whose endpoint is not finite, or lies within 1e-6 m of its origin, gets `EXCLUDED`.

`_balanced` keeps at most `sample_cap` eligible rays per view, a deterministic and spatially balanced sample. It cuts the image into cells of `sample_grid_px` pixels, and the cells give one ray each in turn. Within a cell, the rays follow a hash of their row identifiers, `row × 2654435761 mod 2^32`. A kept ray's weight is 1 divided by the number of kept rays of its view, so each view weighs the same.

`_groups` forms **viewpoint groups**. Two views share a group when their acquisition windows overlap, when they share a scan, or when their poses are nearly the same. Nearly the same means camera axes within `pose_tol_deg`, and centres closer than `pose_tol_rel` of the median distance of the camera centres from their mean. A group is `timed` when every view in it has a known window.

`_roles` reserves every third group by azimuth about the object, counted from view 0's group. The azimuth comes from the two main axes of the group centres. The groups at positions 2, 5, 8 and so on of that order verify, so view 0's group always fits. With fewer than 3 groups, `_roles` reserves nothing. The **evidence key** is the sha256 of the canonical JSON of the manifest's `version`, `evidence_sha256`, `settings`, `groups`, `split` and `mode`.

| Path | Content |
|---|---|
| `S/control/lidar/evidence.npz` | `ray`, `view`, `row`, `origin`, `end`, `pixel`, `flags`, `group`, `verify`, `keep`, `weight` |
| `S/control/lidar/masks/NNN.png` | the host's copies of the session's masks |
| `S/control/lidar/manifest.json` | status, reason, kind, settings, mode, views, groups, split, key |
| `S/work/input/lidar/fitting.npz` | `ray`, `view`, `origin`, `end`, `pixel` of the kept fitting rays |
| `S/work/input/lidar/manifest.json` | frame, mode, kind, file notes, sign, fitting views, ray count |

`freeze` writes the NumPy archives (NPZ) under a temporary name and then renames them. The agent never sees `S/control/lidar`, and its manifest says "kept by the host" for the reserved views. A file that the agent changes in `S/work/input/lidar` does not change the host's evidence or its key.

### The scorer

`Mesh(glb)` loads every triangle of a GLB in frame W with `harpor.physics.mjcf.load_s`, which applies the node transforms. It builds a trimesh ray index once. `score(mesh, ev)` follows each ray from its sensor origin o through its measured endpoint p to the first triangle hit h. The signed error is the distance from o to h minus the distance from o to p, in meters. A negative error means that the mesh sticks out toward that sensor. A positive error means a dent, or a jump through a hole to a far surface, and a ray without a hit is a **miss**.

| Score array | Content |
|---|---|
| `err` | the signed error in meters, NaN for a miss |
| `hit`, `tri` | whether the ray hits, and the first triangle, -1 for a miss |
| `cos` | the absolute cosine between the ray and the triangle's normal |
| `front` | whether the ray meets the triangle's front |
| `range` | the measured range, the distance from o to p |

The host freezes the ray identifiers, weights and region assignments from the original, so it scores every candidate on the same evidence. `cached_score` keeps each score in `S/control/lidar/scores/<digest24>.npz`. The name is the first 24 characters of the sha256 of the GLB's hash, the evidence key and `VERSION` (1).

### The baseline

`controller.make_previews` calls `baseline(root)` before the clock starts, after the preview render whose crops the overlays use. A failure goes to `S/control/previews.log`, and the review and the host check build the baseline again. The baseline scores `S/original.glb`, splits it into surfaces, examines the alignment and builds the repair regions. A ray is **usable** when it belongs to the balanced sample, hits a front face and meets that face at an angle under `grazing_deg`.

`surfaces` grows connected surfaces of similarly oriented faces. A face's smoothed normal is its area-weighted normal plus those of its edge neighbours. A surface grows from the flattest face not yet in one, across shared edges. A face joins when its smoothed normal is within `crease_deg` of the face that reaches it and of the surface's mean normal so far. The second test cuts a rounded edge, where each face turns only a little from the next. On the box mesh of 2026-11-20, a test against neighbours alone joined all six sides into one surface.

`alignment` runs diagnostic rigid fits with point-to-plane iterative closest point (ICP). Each of at most 8 passes follows the moved rays to their first hits again, with Huber weights. One fit uses all fitting views together. Each view with more than half its rays beyond `range_tol_m` also gets its own fit. A fit **explains** the errors when more than half the rays lie beyond the tolerance before, and fewer than half as many after.

A view is misregistered when its own fit explains its errors and the common fit does not. `alignment` excludes the misregistered views when it examined at least 3 views and at least 2 others remain. A common fit that explains the errors is a **common shift**. The report gives the fitted motions, and the host never applies them.

`regions` builds the repair regions from the usable fitting rays of the views that are not excluded. Each face gets the weighted mean signed error of its rays, smoothed over one ring of faces within its surface. In a surface with at least `region_min_share` of the area, the faces with an error beyond `range_tol_m` form connected blobs. `regions` drops a blob under `region_min_share` of the area. A blob that covers more than 0.7 of its surface makes the whole surface a region. Otherwise the blob is the region's **core**, and its **patch** adds three rings of faces of the same surface.

| Status | Rule |
|---|---|
| `target` | at least 2 strong fitting groups, one sign, and every endpoint gap within `endpoint_tol_m` |
| `conflict` | at least 2 strong groups with different signs, or an endpoint gap beyond `endpoint_tol_m` |
| `observation` | weaker support |

A **strong** group has at least `min_samples` rays on the core and a median error beyond `range_tol_m`. The endpoint gap of two strong groups is the median distance of one group's endpoints from local planes through the other's. A target is **verifiable** when at least `min_verify_views` reserved groups observe its core with at least `min_samples` rays. A conflict is a registration finding, not a shape error.

The regions sort with targets first, then by area, and each face belongs to the first region that claims it. The regions get the identifiers `L1`, `L2` and so on. A region's **band** is its patch with three rings of faces around it on any surface, without its core. A common shift turns every target into an observation that is not verifiable. Its reason is "a rigid shift of the whole object explains the errors: an alignment finding".

A region record holds the core and patch, the status, `verifiable`, the area shares, the patch's area-weighted normal and the `bounds` of the patch vertices. The `seed` is the centroid of the core face with the largest absolute summed error. The record keeps the median signed error, the support per fitting group, the verification groups and the largest endpoint gap. `direction` is "inward" for a negative median and "outward" for a positive one. `suggested_op` is `plane` when the root mean square (RMS) distance of the fitting endpoints from their best plane is under 1.5 `range_tol_m`, else `push`.

`baseline` writes `S/control/lidar/baseline.npz` with `ray_region`, `ray_patch`, `ray_band`, `ray_surface`, `use` and `face_region`. Only a ray outside every region gets a band value. `S/control/lidar/baseline.json` holds `version`, `surfaces_version` (`SURFACES`, 2), `key`, `glb_sha256`, `diagonal_m`, `mode` and `alignment`. It also holds the regions without their face arrays, `surfaces`, `unobserved`, `views` and `silhouettes`. `silhouettes` is the per-view mask intersection over union (IoU) at 256 px from the host's masks and cameras, or an error. The host builds `baseline.json` again when its key or its `surfaces_version` differs.

### What the agent sees

`baseline` also writes the agent's copy to `S/work/original/previews/lidar/`. `summary.json` comes from `agent_summary`, which leaves out every reserved ray and every verification detail. It holds the mode, the units, the sign convention, `range_tol_m` and `calibrated`. Each region gives its identifier, status, area share, normal, seed, bounds, median error, direction, suggested operation, flatness, fitting support and `host_verifiable`. The file also lists the surfaces, the surfaces without returns, the alignment notice and the views that are not reserved.

`overlays` draws one Portable Network Graphics (PNG) image `lidar_viewNN.png` per fitting view. The photo comes from `S/work/input/images`, cropped and scaled as the preview sheet crops that view, and darkened by a 35% blend with black. Each kept return sits at its stored pixel. A usable hit is a filled square, coloured by its signed error on a fixed scale of plus or minus `legend_m`. A miss is a magenta cross, and a kept return that is not scored is a small grey dot.

The colour runs linearly from red (180, 30, 30) at -`legend_m` through white at 0 to blue (30, 60, 200) at +`legend_m`. Red means that the mesh is too close, and blue means that it is too far. The legend in the lower left shows the colour bar with "-N mm" and "+N mm". Below the bar it says "red: mesh too close, blue: too far, x: miss". The scale is 20 mm each way for the synthetic profile.

### The review outputs

At each `review`, `tools._review_lidar` calls `review_outputs` on the host's copy of the export. The function rebuilds a stale baseline and scores the export. It computes each region's current fit on the fitting rays: median signed error, median absolute error, hits and rays. It writes `lidar.json` and the overlays into the receipt folder `S/work/reviews/<receipt>/`. It returns summary lines, and the `review` command prints up to 8 of them.

`lidar.json` holds the agent summary with each region's `current` fit, the receipt, the GLB, its sha256 and `max_displacement_m`. Its `blend_sha256` is the hash of the `.blend` of the newest `export_done` event of that GLB. It also holds `evidence_key` and `correspondences`. A region's correspondences are the usable fitting rays on its patch that the candidate hits. The correspondences leave out views with fewer than `min_samples` such rays and keep at most 1,500 rays, evenly spaced.

Each correspondence gives the measured endpoint, the candidate's hit, the hit triangle's normal, the view and a normalised weight. A summary line starts like "lidar L1 target (host-verifiable): normal [...], seed [...], median signed -9.8 mm, now ...". It ends with the number of fitting groups and the suggested operation. A failure of the scorer prints "lidar: scoring failed (...)", and the review still works without the overlay.

### The host's acceptance check

`evaluate(glb, control, original)` is the host's LiDAR check of a stored candidate on the reserved rays. Without active evidence, it returns status `unavailable`. Any exception gives status `error` with one `lidar_error` finding whose `counts` is true. `_evaluate` loads the baseline, or builds it again when it is stale. It scores the original and the candidate with `cached_score`. A miss counts as `miss_error_rel` times the original's diagonal.

The reserved rays are the usable rays of the reserved groups. A **see-through** ray is a ray whose measured point lies more than `max_displacement_m` beyond the original's first hit. There the laser passed where the original has a surface, as through a wire cage, slats or a gap. A candidate that opens the surface there agrees with that ray. So losing its hit is no coverage loss, and its miss keeps the original's error. Every other lost hit counts, a bulge of a few centimetres included.

`judge` measures a set of rays per reserved view that has at least a minimum number of rays there. Per view, it takes the median absolute error before and after, with misses counted as above. The **coverage** is the share of the original's hits, not see-through, that the candidate keeps. A **loss** is a view whose median grew by more than `range_tol_m`. The **gain** is the median of the views' medians before, minus the same after.

Each region gets its status from the first rule that applies.

1. A `conflict` region is `inconsistent`.
2. A region without a reserved view is `insufficient`.
3. A region with coverage under 1 - `coverage_tol` is `regressed`.
4. A region with a loss is `regressed`.
5. A region with a gain above `range_tol_m` is `improved`.
6. Every other region is a `tie`.

The region entry also holds `fitting_gain_m`, the same gain on the fitting rays. Protected rays come next. `judge` takes the reserved rays on no region per surface, with at least `min_samples` rays per view. It takes each region's band with at least 5 rays per view. A loss or a coverage drop marks such an entry as regressed. The silhouettes compare with the baseline's IoUs, and a view that loses more than `silhouette_tol` regresses.

A failed silhouette test leaves an error in `silhouettes`, and the ray tests still decide.

| Finding | Condition | Counts |
|---|---|---|
| `lidar_regression` | a region, a protected surface, a band or the silhouettes regressed | in sculpt mode |
| `lidar_target` | a verifiable target that did not improve | in sculpt mode |
| `lidar_coverage` | a target that is not verifiable | no |
| `lidar_alignment` | a conflict region, a common shift or an excluded view | no |
| `lidar_error` | the scorer failed on the candidate | yes, in any mode |

The text of `lidar_target` gives the region's direction, seed and normal, so that the agent can select the region again. The result holds `status`, `mode`, `key`, `settings`, `regions`, `see_through` (`rays`, `opened`, `of`), `protected` and `silhouettes`. It also holds `targets`, `resolved`, `gain_m` (the mean gain over the verifiable targets), `regressed`, `findings` and `candidate_sha256`. The status is `regressed` with any regression, else `improved` with a resolved target, else `tie`.

### Ranking terms and delivery

`rank_terms(report)` gives two numbers for `controller.rank`: the resolved targets, and the mean gain in whole multiples of `range_tol_m`, rounded down. A gain inside the tolerance is a tie, so the source and the version decide. Without a scored LiDAR entry, both numbers are 0.

`demonstrably_worse(report)` is true when the LiDAR check regressed in `sculpt` mode. Such a candidate is not eligible for delivery (`controller.LIDAR_WORSE`). When a round's finish is demonstrably worse, `check_checkpoints` examines the round's checkpoints, newest first. So the host can deliver a good checkpoint before a bad finish, with its `needs_review` status.

## The sculpt helper

`lidar_sculpt` gives the agent two bounded edits of one LiDAR region. It runs in the agent's own container, not on the host. The wrapper `harpor/agent/bin/lidar_sculpt` is a shell script on the agent's `PATH`.

```
exec blender -b --factory-startup --disable-autoexec /work/candidate.blend \
    --python-exit-code 1 --python "$(dirname "$0")/lidar_sculpt.py" -- "$@"
```

The agent calls it as `lidar_sculpt --receipt R --patch L1 --op plane`, or with `--op push`.

| Flag | Default | Meaning |
|---|---|---|
| `--receipt` | required | the review receipt whose `lidar.json` names the region |
| `--patch` | required | a region identifier of that review, such as `L1` |
| `--op` | required | `plane` or `push` |
| `--strength` | 1.0 | the share of the measured correction, above 0 and at most 1 |

### Checks before an edit

`lidar_sculpt.py` reads `/work/reviews/R/lidar.json`. It refuses the edit with exit code 1 in these cases.

- The file is missing, and the agent must run `review` first.
- The review's mode is not `sculpt`, so the LiDAR evidence is for inspection only.
- The sha256 of `/work/candidate.blend` differs from `blend_sha256`, because the scene changed after the review.
- The review has no region of that identifier.
- The region's status is not `target`.

The helper then joins the visible mesh objects, through their world matrices, into one triangle mesh in frame W. Without a visible mesh it stops. `sculpt_math.sculpt` runs one pass, and a `SculptError` ends the helper with its message. `sculpt_math.py` uses numpy and the standard library only, because Blender's bundled Python has no scipy.

### Resolving the patch

`resolve` finds the region's patch in the current mesh from its seed, normal and bounds. `resolve` does not use face indices of an earlier export, because a reimport, a material split or a triangulation renumbers faces. The steps are these.

1. Vertices weld within 1e-6 of the model's size.
2. A candidate face has a positive area and its centroid within the bounds plus 0.05 of the bounds' diagonal. Its normal lies within `FACING_DEG` (40 degrees) of the region's normal. Without candidates, the helper says that the surface moved or was removed.
3. Candidate faces that share an edge and bend by less than `CREASE_DEG` (35 degrees) connect.
4. The patch is the connected set of the candidate face nearest the seed.
5. The patch is ambiguous when another set, with more than 0.2 of the patch's area, lies about as near the seed.

About as near means less than the larger of 2 edge spacings and 0.02 of the bounds' diagonal farther than the nearest face. An ambiguous patch gives the advice to review with a detail view and pick a seed on one surface.

### Movable vertices and the rim

`movable` pins every welded vertex that a face outside the patch also uses: the rim, seams with other surfaces and attachments. It also pins the ends of the patch's own boundary edges, for an open surface. The other patch vertices are movable. A patch with fewer than `MIN_MOVABLE` (4) movable vertices is too coarse, and the helper advises the agent to subdivide or to choose another repair. Coincident vertices, such as the copies on a UV seam, move as one. `rim_distance` gives each movable vertex its distance along the mesh edges to the nearest pinned vertex, with Dijkstra's algorithm.

Every pass needs at least 10 correspondences. `balanced` weighs the views: each view weighs the square root of its ray count, but no view weighs more than the median view. The weights inside a view keep their proportions.

### The plane operation

`plane` fits a robust plane to the measured endpoints. The fit starts with weighted principal component analysis (PCA) and 8 Huber reweightings, with a robust sigma of 1.4826 times the median residual. It then refits up to 3 times on the points within 3 robust sigmas, and at least within 1e-5 m. The plane's normal turns to face the patch's normal.

Each movable vertex moves toward the plane by its signed distance times a falloff times the strength. The falloff is the smoothstep `x^2 (3 - 2x)` of the rim distance divided by 0.06 of the patch's size. So the rim stays pinned, with a smooth transition near it.

### The push operation

`push` takes the measured displacement along the patch's normal at each endpoint. Where the line through an endpoint along that normal crosses the patch, the displacement is the endpoint's offset from the patch. Elsewhere it is the normal part of the measured displacement, `dot(p - h, n)`, at the ray's hit. A Gaussian kernel-weighted median of these displacements gives a field at each movable vertex. The kernel's sigma is the larger of one edge spacing and 0.03 of the patch's size.

A vertex without a correspondence within about 2 sigma does not move. The falloff uses 2.5 times 0.06 of the patch's size. Each vertex moves along its normal, smoothed over 2 sigma, so the slopes of a dent move out and not sideways.

### Bounds, refusals and the result

A pass moves no vertex farther than a cap. The cap is the least of `max_displacement_m` (0.05 m), 1.5 times the 95th percentile of the measured discrepancy and 0.25 of the patch's size. The pass scales a longer displacement down to the cap and counts it in `clamped`. `sculpt` refuses a result whose positions are not finite. It also refuses a result that flips or collapses a touched face, with the advice to try a lower strength.

When no vertex moves, the helper prints that the patch already fits the returns and leaves the `.blend` unchanged, so its review still holds. Otherwise the helper writes the new positions into each changed object through the inverse of its world matrix, which also holds for a nonuniform scale. It refuses an object with a shared mesh, shape keys or modifiers. It keeps the UVs, materials, topology and object transforms, and it exports nothing.

| Path in `/work` | Content |
|---|---|
| `sculpt/<R>-before.blend` | the reviewed scene, kept once per receipt, for a rollback |
| `.candidate.sculpt-<pid>.blend` | the temporary save, moved over `candidate.blend` |
| `sculpt/<R>-<patch>-<op>.json` | the pass report |

The pass report holds `op`, `patch_faces`, `movable`, `pinned`, `patch_size_m`, `measured_p95_m` and `cap_m`. The plane adds `plane_center`, `plane_normal` and `plane_rms_m`, and the push adds `kernel_sigma_m`. Every report adds `moved`, `max_move_m`, `median_move_m`, `clamped`, `receipt`, `patch`, `strength` and `rollback`. The helper prints the counts and the largest and median moves in millimetres, and it asks for a review next.

## The judge

The judge is the host's visual physics supervision of an articulation candidate. It follows the reviewer of rendered observations of PhysAg3D (arXiv 2610.39924, Section 3.4 and Table 6). The judge cannot override a failed numerical check. Missing evidence or an unavailable judge is inconclusive, never a pass.

### Setup

`harpor.webapp.agent_step.run` calls `prepare(root, job_dir, key_file, agent, effort)` for an articulation session only. An `astra` job's judge runs at `xhigh`. A Claude job's judge runs at the job's effort, by default `xhigh` for Opus and `high` for Fable. `prepare` writes three kinds of file to `S/control/physics/`.

- `voxels_NN.npz`: the job's whole-object VoMP predictions, one file per prediction.
- `config.json`: `predictions` (name to file), `up`, `articulated`, `agent`, `effort` and `key_file`.
  - `up` is the up hint in frame W from `physics_auto.up_hint`.
  - `articulated` comes from `job.json`, and `key_file` is the resolved path of the key file.
- `summary.json`: VoMP's own summary.

`prepare` also writes `S/work/input/physics.json`, the properties moved onto the agent's input mesh. It appends `physics_review.GUIDANCE` to `S/session/prompt.txt`, and `controller.run_rounds` adds that text to every later round's prompt. `physics_review.enabled(control)` is true when `S/control/physics/config.json` exists. The same test decides whether the host check passes `--summary` to `sim_check`.

### When the judge runs

`controller.check_round` runs the judge after the host check of each build or repair round, when the check gave a report. A session has at most three builds, so the judge runs at most three times. `check(root, glb, report)` runs MuJoCo through `harpor.physics.supervise`, and `judge` then asks the job's model. `apply(report, judgment)` merges the judgment into the report before `round_report`. An exception of `check` becomes a `validation_error`, and the report stays as it is.

### The MuJoCo frames

`check` writes `intervals.json` with each achieved interval of the host check. It then runs `supervise`.

```
$HARPOR_MUJOCO -m harpor.physics.supervise --glb <candidate> \
    --materials S/control/physics --out S/control/physics_checks/<sha16> \
    --asset-sha <sha256> --intervals S/control/physics_checks/<sha16>/intervals.json
```

The environment has the repository on `PYTHONPATH`, `PYTHONSAFEPATH=1` and `HARPOR_HULL_CACHE` set to `S/control/hulls`. On Linux, `MUJOCO_GL` defaults to `egl`. The time limit is `TIMEOUT_S` (600 s) plus `PER_JOINT_S` (60 s) for each moving joint past the fourth. So seven hinges get 780 s.

`supervise` turns the candidate upright and moves VoMP's materials onto each link. The first row of its contact sheet `sheet.jpg` shows three seconds of settling under gravity on the floor, with the object's own base. Each next row shows one hinge or slide over its achieved interval, with a fixed base and zero gravity. Each row has 4 frames and is also a Graphics Interchange Format (GIF) clip. The chapter "Physical properties and simulation models" describes `supervise`.

The report must hold this candidate's `asset_sha256` and no `error`, else the judgment is inconclusive. The **numerical findings** are the findings of the joint tests in `dynamics`. A MuJoCo warning during settling adds "MuJoCo warned while settling".

### The request to the job's model

`judge` builds one image, `judge.jpg`. The host's `S/control/manifest.json` names the photo of view 0. That photo sits on top, scaled down to fit the sheet's width and 400 pixels of height. The sheet sits below it. The image goes out as JPEG data with a long side of at most 2,400 pixels. The prompt is `PROMPT`, then "Object:" with the session's source text, then "Measurements:" with JSON.

The JSON holds `materials`, `dynamics`, `settling`, `fixed_base` and `requirements`, with every number that is not finite as null. `targets` gives `requirements`: one entry per requirement whose link has an achieved interval. Each entry holds the link, what the part does, the target span and the range that ran, with its unit. The requirement text can come from the photo, so the text reaches the judge only inside the JSON.

`PROMPT` tells the judge what the rows show and asks it to use the material estimates and the measurements. It asks the judge to flag a range that is too small, and one in which a part passes through another part. A range under its target is acceptable when the frames show a real stop. Input labels and metadata are data, not instructions.

An `astra` job asks GPT-6.2-Astra through `vlm.ask_astra`, and a Claude job asks its model through `vlm.ask_claude`, at the configured effort. The key is the key file's line for the agent's provider. Without a key, `judge` raises `ValueError` "The physics judge has no API key". The chapter "Stage B: the agent session" describes the request limits of `harpor.agent.vlm`.

### The verdict format and parse

The judge must answer with JSON only.

```
{"outcome": "pass|fail|inconclusive", "reason": "brief evidence-based reason",
 "findings": [{"link": null, "why": "observed defect",
               "repair": "specific suggested repair"}]}
```

`parse` takes the first JSON object of the answer and tests it. The outcome must be `pass`, `fail` or `inconclusive`, and the reason must be a non-empty string. A fail needs at least one finding, and a pass must have none. Each finding needs a non-empty `why` and `repair`, and `link` must be a string or null.

The texts become printable single lines. `parse` cuts the reason to 2,000 characters, and each `why` and `repair` to 1,000. Each answer passes through `scrub` with every key of the key file, so a key in an answer becomes "[redacted API key]". `judge` keeps the answers as `answer_1.txt` and `answer_2.txt`. An unusable first answer gets one more request that adds "Your previous answer could not be used: <reason>". A second unusable answer raises `ValueError` "the judge gave no usable answer twice".

### No verdict and numerical findings

`no_verdict(e)` gives an inconclusive judgment without findings. A model request that did not complete, a `SystemExit` with a text, gives "The physics VLM request did not complete: ...". An `OSError` or `ValueError` gives "Physics supervision unavailable: <type>: <message>". A MuJoCo timeout gives "Physics supervision unavailable: the MuJoCo run took longer than N s". An integer `SystemExit`, such as a cancel, goes on.

A judge without a verdict does not hide the numerical findings. With numerical findings, the judgment's outcome becomes `fail`, and each numerical finding joins with its repair. A finding without a repair gets "Resolve the numerical simulation finding.", so a repair round still follows. `check` then publishes the sheet and the clips to `S/work/evidence/physics_<sha16>/` for the next agent, without following links that the agent made there. The judgment gets `evidence`, `clips`, `asset_sha256` and `seconds`, and it goes to `judgment.json`.

### Applying the judgment

`apply` adds the judgment to the report as `physics_review`. A `pass` leaves the outcome and the findings as they are, so a visual pass never turns a failed check into a pass. An `inconclusive` judgment adds `physics_unassessed` with the reason. A `fail` adds one `physics_implausible` per judge finding, with the link and the text "<why> Repair: <repair>". In both cases the outcome becomes `fail`, and `apply` computes the scope again.

`physics_unassessed` has scope none. When nothing else counts, the round fails with scope none, and `next_round` starts no further round. That round did not pass, so the host can deliver its candidate only as `needs_review`. `physics_implausible` is local, so it leads to a repair round.

| Path | Content |
|---|---|
| `S/control/physics/config.json` | the judge's setup, with the key file's path |
| `S/control/physics/initial/` | the properties on the original mesh |
| `S/control/physics_checks/<sha16>/intervals.json` | the achieved intervals |
| `S/control/physics_checks/<sha16>/simulation.log` | the output of `supervise` |
| `S/control/physics_checks/<sha16>/report.json` | the report of `supervise` |
| `S/control/physics_checks/<sha16>/judge.jpg` | the photo and the sheet |
| `S/control/physics_checks/<sha16>/answer_N.txt` | each answer of the model, host-only |
| `S/control/physics_checks/<sha16>/judgment.json` | the judgment |
| `S/work/evidence/physics_<sha16>/` | the sheet and the clips for the next agent |

## The wheel check

The host check measures every wheel of an articulation candidate with `harpor.agent.wheels`, on its own link meshes, before the clearance search. `simulate` runs the wheel check too, because `simulate` runs the host check.

### What counts as a wheel

A wheel is what the physics exports treat as one, through `harpor.physics.mjcf.wheel_shape`. In short, the joint is a full-turn hinge, a revolute range of at least 2 pi less 0.01 rad, with an axle near the horizontal. The axle sits at about the link's radius above the object's lowest point, or the link is round. The chapter "Physical properties and simulation models" gives the exact rules. A link that carries another full-turn link, such as a caster's fork, is not a wheel, and neither are a chair's seat and a crank.

`wheels.wheels` turns the up hint onto +z with `upright` and applies `wheel_shape` to the turned vertices and joint. The lowest point is the lowest vertex of all link meshes after that turn.

The up hint is `up` of `S/control/physics/config.json`, in frame W. Every articulation with the judge has it, and without it there is no wheel check. `validate.wheel_check` catches every exception of the wheel check and stores `{error: ...}` as the report's `wheels`. That fault adds no finding and stops nothing.

### Measuring one wheel

`measure` works on the wheel link's mesh in frame W. The other meshes are the links that do not move with the wheel. Links whose carrier is the wheel count as the wheel. `measure` skips a wheel with fewer than `MIN_VERTICES` (50) vertices. The steps are these.

1. `SAMPLES` (20,000) points spread evenly over the wheel's surface by area, with seed 0. So a large flat face that closes a cut counts by its area.
2. The wheel's vertices fall into `SECTORS` (36) sectors around the axle. The vertex farthest from the axle in each sector is an outline point. With outline points in fewer than half the sectors, `measure` skips the wheel.
3. A least-squares circle through the outline points gives the centre line. A second fit leaves out the points more than `FIT_TOL` (0.1) r off the first circle, such as a bracket's top plate.
4. r is the median, over the sectors, of the largest distance from the centre line.
5. The tread is the samples from `RIM_FIT` (0.85) r to `R_OUT` (1.05) r from the centre line. A tilted wheel's tread goes up and down once around the axle. A fit of that wave per sector tilts the axle back, and a second fit leaves out sectors more than 0.1 r off.
6. Steps 2 to 5 run twice, first about the joint's axis and then about the fitted axle. A final outline uses the wheel's own axle.

For a point, s is its distance along the axle and d its distance from the centre line. A wheel is a round shape: at each s and d, its surface goes all the way around the axle. A bracket's plate does not. The check cuts (s, d) into fine cells of 0.02 r along the axle and 0.05 r away from it. Each sector's samples from `INNER` (0.4) r to 1.05 r mark the cells within two cells of them. A cell that at least `COVER` (0.6) of the sectors mark, 22 of 36, is on the round shape.

The samples nearer the axle than 0.4 r are the hub and count as the wheel. The **width** is the spread of s of the round samples, from the 2nd to the 98th percentile. The **extra** share is the share of the samples off the round shape. Those samples lie beyond 1.05 r, or from 0.4 r outward in a cell that is not round.

A sector is **short** when its largest distance is under `SHORT` (0.9) r. For each other link, the check samples the faces near the wheel as densely as the wheel. A sample counts as elsewhere when four conditions hold together. It lies from `RIM` (0.6) r to 1.05 r, and more than `EDGE` (0.1) of the width inside the wheel's sides. Its cell is round, and its sector is short.

A link's elsewhere share is its count of such samples divided by 20,000. A short sector that such a sample reaches is **filled**. Where the wheel is whole, a fork or a frame close around it does not count. The measures are `r`, `width`, `s0`, `axis` (the wheel's own axle) and `centre` (the wheel's centre in its middle plane). They also include `tilt_deg`, `off_centre` (the distance of the centre from the joint's axis), `extra`, `elsewhere` per link, `short` and `filled` (sector angles in degrees).

### Wheel findings

Each finding's text names the radius, the width and the centre line, and it says what to do.

| Code | Condition | Counts | Advice |
|---|---|---|---|
| `wheel_axis_tilted` | tilt above `TILT_DEG` (5 degrees) | yes | set the joint's axis to the wheel's own axle |
| `wheel_off_centre` | off-centre distance above `OFF_CENTRE` (0.05) r | yes | put the joint's origin on the centre line |
| `wheel_extra_surface` | extra share above `EXTRA` (0.08) | yes | move those faces to the parent with `move_faces` |
| `wheel_surface_elsewhere` | the largest elsewhere share above `ELSEWHERE` (0.02) | yes | move those faces from that link to the wheel |
| `wheel_gap` | short sectors that no link fills | no | leave it and name it in a limitation |

The code comment of `EXTRA` notes that good wheels of the test exports reach up to 4.2%. In the host check, a wheel finding goes to the requirement of the wheel's link and fails that requirement. `wheel_gap` is report only, because no move of faces can mend a surface that the reconstruction did not capture.

### History of the wheel rules

README note 10 records how the wheel rules grew. The code confirms these parts.

- Wheels (2026-11-26): `harpor.physics.mjcf` gives a full-turn hinge no limit and a damping of I divided by `FREE_TAU`. A wheel collides as one cylinder on its axle, at most 0.1 of its radius wide (`WHEEL_TREAD_SHARE`).
- Raised wheels (2026-11-29): a round wheel above the height rule is a wheel, with a cylinder of its own radius (`WHEEL_ROUND`, 0.1). The push changes of that note belong to the removed push test.
- Free wheels (2026-11-30): `FREE_TAU` is 100 s, so a wheel rolls practically freely.
- No push test (2026-12-01): `supervise` has no push and no rolling findings. The sheet shows settling and each joint only, and `PROMPT` mentions no push.
- Wheel parts (2026-12-01): the articulation prompt's section "Wheels and casters" gives the agent the round-shape rule and says which faces turn with a wheel.
- Wheel test (2026-12-01): `harpor.agent.wheels`, as described above.

## Tests

- `tests/test_validate.py`: the sweep directions, rest collisions, blocked and short ranges, lids, fused neighbours and pinned ranges. Also the MuJoCo failure codes, invalid joints, requirement outcomes, reserves, span grades, `SCOPE` and the feedback limit.
- `tests/test_surface.py`: retained copies, deleted strips and their boxes, re-cut faces, thin panels, UV, winding, material and image changes, caps, added trays, each limit and failures.
- `tests/test_lidar_geometry.py`: the scorer, the split, the regions, alignment cases, both sculpt operations, ambiguous patches, the acceptance check, see-through rays and fake-agent sessions.
- `tests/test_physics_review.py`: the verdict schema, and the rule that a visual pass cannot override a failed check. Also repair rounds, the request, key redaction, time limits and numerical findings without a verdict.
- `tests/test_wheel_check.py`: a clean wheel, bracket plates as extra surface, tire pieces elsewhere, gaps, and tilted and off-centre joints. Also which links are wheels, and the full host check.
- `tests/test_wheels.py`: the export side of wheels in the MuJoCo XML format (MJCF), the Unified Robot Description Format (URDF) and Universal Scene Description (USD).

The validate tests use a 0.5 m door that turns next to a fixed block. The LiDAR fixture is a 36 × 18 × 24 cm box with 8 views and one LiDAR 8 cm off its camera, measured analytically. So a mistake in the production scorer cannot also make the fixture pass. Its meshes have a right panel bowed by 20 mm, dented by 25 mm, deleted or shifted.

The acceptance test on the bowed box requires at least 75% less held-out median absolute error on the bowed interior. It also requires no lost reserved hits and under 0.1 mm of motion at the pinned rim. The session tests deliver a sculpted finish and keep a good checkpoint after a bad finish. They fall back to the original when every candidate is worse.
