# Facts of agent G: host checks, the judge and LiDAR geometry

S is the agent session folder `J/agent/s`. Inside the agent's containers, `S/work` is `/work`.

## Files

| Path | Written by | Read by | Content |
|---|---|---|---|
| `S/control/validate/<sha16>/candidate.glb` | `validate.check` | every step of the host check | the host's copy of the candidate, named by the first 16 hex characters of its sha256 |
| `S/control/validate/<sha16>/report.json` | `validate.check` | `validate.check` (cache) | the cached report with its `key`, absent after a failed step |
| `S/control/validate/<sha16>/model.glb` | `validate.run_sim` | `harpor.physics.sim_check` | the copy with joints marked with frame S, keeping frame W's numbers |
| `S/control/validate/<sha16>/intervals.json` | `validate.run_sim` | `harpor.physics.sim_check` | `{link: [lower, upper]}` of the achieved clearance intervals |
| `S/control/validate/<sha16>/sim/` | `harpor.physics.sim_check` | `validate.run_sim` | `report.json` (asset_sha256, joints with states, findings), `summary.json`, `mjcf/` |
| `S/control/validate/<sha16>/sim.log` | `validate.run_sim` | people | output of the MuJoCo subprocess |
| `S/control/validate/<sha16>/properties/` | `physics_review.simulation_summary` | `sim_check --summary` | VoMP materials moved onto the links (`summary.json`, `links/`), only with the judge set up |
| `S/control/ranges.json` | `validate.pin` | `validate.check`, `validate.floors_hold` | per joint, key "link name, vertical bar, joint type": the widest `[l0, h0]` at a round's end |
| `S/control/hulls/` | `sim_check`, `supervise` | `sim_check`, `supervise` | convex decomposition cache (`HARPOR_HULL_CACHE`) shared by the host check and the judge |
| `S/control/manifest.json` | `controller.prepare_session` | `validate.mode_of`, `lidar_geometry.overlays`, `lidar_geometry.silhouettes`, `physics_review.judge` | session mode, views (K, w2c, image, mask), source text |
| `S/control/parts.json` | `controller.prepare_session` | `validate.requirements`, `tools.reserves`, `physics_review.targets` | the host's copy of `run/parts.json`, key `requirements` |
| `S/control/lidar/manifest.json` | `lidar_geometry.freeze` | `validate.check`, `lidar_geometry.*`, `controller.lidar_mode`, `evidence.lidar`, `controller.run_session` | version, status, reason, kind, settings, mode {requested, effective}, views, groups, split, key, evidence_sha256 |
| `S/control/lidar/evidence.npz` | `lidar_geometry.freeze` | `lidar_geometry.load_evidence` | arrays ray, view, row, origin (W, m), end (W, m), pixel, flags, group, verify, keep, weight |
| `S/control/lidar/masks/NNN.png` | `lidar_geometry.freeze` | `lidar_geometry.silhouettes` | host copies of the session's masks |
| `S/control/lidar/scores/<digest24>.npz` | `lidar_geometry.cached_score` | `lidar_geometry.cached_score` | score arrays err, hit, tri, cos, front, range per ray |
| `S/control/lidar/baseline.json` | `lidar_geometry.baseline` | `review_outputs`, `_evaluate`, `evidence.lidar` | version, surfaces_version, key, glb_sha256, diagonal_m, mode, alignment, regions, surfaces, unobserved, views, silhouettes |
| `S/control/lidar/baseline.npz` | `lidar_geometry.baseline` | `review_outputs`, `_evaluate` | ray_region, ray_patch, ray_band, ray_surface, use, face_region |
| `S/control/previews.log` | `controller.make_previews` | people | gets the line "lidar baseline failed: ..." on a baseline failure |
| `S/work/input/lidar/fitting.npz` | `lidar_geometry.freeze` | the agent | ray, view, origin, end, pixel of the kept fitting rays |
| `S/work/input/lidar/manifest.json` | `lidar_geometry.freeze` | the agent | frame, mode, kind, files, sign, fitting_views, reserved_views ("kept by the host"), rays |
| `S/work/original/previews/lidar/summary.json` | `lidar_geometry.baseline` | the agent | agent summary: regions, surfaces, unobserved surfaces, alignment, non-reserved views |
| `S/work/original/previews/lidar/lidar_viewNN.png` | `lidar_geometry.baseline` | the agent | overlay of the original's signed errors per fitting view |
| `S/work/reviews/<receipt>/lidar.json` | `tools._review_lidar` (`review_outputs`) | the agent, `lidar_sculpt.py` | agent summary with current fits, receipt, glb, sha256, blend_sha256, max_displacement_m, evidence_key, correspondences |
| `S/work/reviews/<receipt>/lidar_viewNN.png` | `tools._review_lidar` | the agent | overlay of the candidate's signed errors per fitting view |
| `S/work/sculpt/<R>-before.blend` | `lidar_sculpt.py` | the agent (rollback) | the reviewed scene, kept once per receipt |
| `S/work/sculpt/<R>-<patch>-<op>.json` | `lidar_sculpt.py` | the agent | pass report (op, counts, cap_m, moves, plane or kernel values, rollback) |
| `S/work/.candidate.sculpt-<pid>.blend` | `lidar_sculpt.py` | `lidar_sculpt.py` | temporary save, moved over `candidate.blend` |
| `S/work/evidence/round_NN.json` | `controller.check_round` | the next agent | the round report of `validate.round_report` |
| `S/control/physics/config.json` | `physics_review.prepare` | `physics_review`, `validate.wheel_check` (up), `validate.run_sim` (enabled) | predictions, up (W), articulated, agent, effort, key_file |
| `S/control/physics/summary.json` | `physics_review.prepare` | `simulation_summary`, `supervise` | VoMP's own summary |
| `S/control/physics/voxels_NN.npz` | `physics_review.prepare` | `simulation_summary`, `supervise` | VoMP whole-object predictions |
| `S/control/physics/initial/` | `physics_review.prepare` | `physics_review.prepare` | properties on `S/original.glb` (`summary.json`, `links/`) |
| `S/work/input/physics.json` | `physics_review.prepare` | the agent | the properties on the agent's input mesh |
| `S/control/physics_checks/<sha16>/intervals.json` | `physics_review.check` | `supervise` | achieved intervals |
| `S/control/physics_checks/<sha16>/simulation.log` | `physics_review.check` | people | output of `supervise` |
| `S/control/physics_checks/<sha16>/report.json` | `supervise` | `physics_review.check` | asset_sha256, materials, dynamics, settling, fixed_base, sheet, clips |
| `S/control/physics_checks/<sha16>/sheet.jpg`, `test_NN.gif` | `supervise` | `physics_review.judge`, `check` | contact sheet (4 frames per row) and one clip per row |
| `S/control/physics_checks/<sha16>/judge.jpg` | `physics_review.judge` | sent to the model | photo of view 0 above the sheet |
| `S/control/physics_checks/<sha16>/answer_1.txt`, `answer_2.txt` | `physics_review.judge` | people | each model answer, scrubbed of keys |
| `S/control/physics_checks/<sha16>/judgment.json` | `physics_review.check` | people | outcome, reason, findings, agent, attempts, evidence, clips, asset_sha256, seconds |
| `S/work/evidence/physics_<sha16>/` | `physics_review.check` | the next agent | copies of the sheet and the clips |
| `J/run/lidar/geometry/index.json` | `harpor.webapp.views.build_run` | `agent_step.geometry_request`, `lidar_geometry.freeze` | per-view NPZ files with sha256, kind, profile, metric_scale |

## Environment variables

| Name | Default | Read by | Meaning |
|---|---|---|---|
| `HARPOR_MUJOCO` | none | `validate.run_sim`, `physics_review.check` | the Python of `envs/mujoco`, split like a shell command |
| `HARPOR_HULL_CACHE` | set by the host to `S/control/hulls` | `sim_check` and `supervise` subprocesses | convex decomposition cache folder |
| `PYTHONPATH` | set by the host to the repository | MuJoCo subprocesses | import path of `harpor` |
| `PYTHONSAFEPATH` | set by the host to `1` | MuJoCo subprocesses | no script folder on `sys.path` |
| `MUJOCO_GL` | `egl` on Linux when unset | `supervise` subprocess | MuJoCo rendering back end |

## Private files and folders

| Path | Mode | Content |
|---|---|---|
| `S/control/lidar/` | default, not mounted in the agent's containers | authoritative returns, split, settings, mask copies, scores and baseline |
| `S/control/validate/` | default, host-only | host copies of candidates and cached reports |
| `S/control/physics/config.json` | default, host-only | the path of the key file (`key_file`), not the key |
| `S/control/physics_checks/<sha16>/answer_N.txt` | default, host-only | raw model answers, after `scrub` of every key of the key file |
| the key file named in `config.json` | as the web app keeps it | `OPENAI_API_KEY` or `ANTHROPIC_API_KEY`, read by `physics_review.judge` |

## Constants

| Name | Value | File | Meaning |
|---|---|---|---|
| `VERSION` | 8 | `harpor/agent/validate.py` | report version: 3 added LiDAR and the full key, 4 see-through, 5 surface split, 6 joints, 7 lids, 8 wheel check |
| `HOST_CHECK_TIMEOUT_S` | 600 s | `harpor/agent/validate.py` | time of the check at a round's end |
| `SHRINK`, `REDUCTIONS` | `2/3`, 2 | `harpor/agent/validate.py` | sweep interval `[l0, h0] (2/3)^n`, n at most 2 |
| `STEPS` | 4 | `harpor/agent/validate.py` | sweep states each way from rest |
| `MIN_SHARE` | 0.2 | `harpor/agent/validate.py` | retained span's share of the widest span, and of a span target |
| `MIN_HINGE` | 10 degrees (0.1745 rad) | `harpor/agent/validate.py` | smallest retained span of a hinge |
| `MAX_REST_SHARE` | 0.05 | `harpor/agent/validate.py` | share of moving samples that can lie deep in a neighbour (owner, 2026-11-26) |
| `SPAN_TOL` | 5 degrees (0.0873 rad) | `harpor/agent/validate.py` | achieved span meets a span target within this |
| `KEPT` | 0.5 | `harpor/agent/validate.py` | share of its own native area that a requirement's link keeps |
| `MIN_STATES` | 3 | `harpor/agent/validate.py` | states of a trajectory (paper A.6) |
| `MISSING` | `ModuleNotFoundError`, `ImportError` | `harpor/agent/validate.py` | `sim_check` errors that mean `sim_unavailable` |
| `MAX_FEEDBACK`, `MAX_TEXT` | 6,000 and 300 characters | `harpor/agent/validate.py` | feedback length, and one string in it |
| `FINISHED` | complete or unchanged (refinement), articulated (articulation) | `harpor/agent/validate.py` | verdicts that end a round |
| `VERTEX_TOL` | 1e-5 D | `harpor/agent/surface.py` | vertex match distance |
| `UV_TOL` | 1e-4 | `harpor/agent/surface.py` | UV corner move that counts as a change |
| `NEAR` | 0.005 D | `harpor/agent/surface.py` | near-surface distance of an unmatched face |
| `SAMPLES`, `MAX_SAMPLES` | 4 per (NEAR D)^2, 2,000,000 | `harpor/agent/surface.py` | candidate surface samples (at least 1,000) |
| `NEIGHBOURS` | 16 | `harpor/agent/surface.py` | samples near a centroid for the facing test |
| `CAP_UV_AREA` | 1e-12 | `harpor/agent/surface.py` | UV area under which a face is a cap |
| `TILES`, `IMAGE_TOL` | 16, 6.0 of 255 | `harpor/agent/surface.py` | image tile grid and largest tile difference of the same image |
| `FACTOR_TOL` | `6/255` | `harpor/agent/surface.py` | material factor difference |
| `MAX_IMAGE_PIXELS` | 8192 × 8192 | `harpor/agent/surface.py` | largest image decoded, and a larger one fails `compare` and `check_glb` |
| `LIMITS` | deleted 0.02, uv 0.01, material 0.01, flipped 0.01 | `harpor/agent/surface.py` | surface finding limits, shares of native area |
| `IDENTITY` | 0.5 | `harpor/agent/surface.py` | smallest present share |
| `REGIONS` | 5 | `harpor/agent/surface.py` | lost-region boxes |
| `VERSION` | 1 | `harpor/agent/lidar_geometry.py` | evidence, scorer and settings version |
| `SURFACES` | 2 | `harpor/agent/lidar_geometry.py` | version of the surface split in `baseline.json` |
| `DEFAULT_MODE` | `inspect` | `harpor/agent/lidar_geometry.py` | mode of a job record without `lidar_geometry` |
| flags | IN_MASK 1, BOUNDARY 2, MIXED 4, CONF_MISSING 8, CONF_LOW 16, EXCLUDED 32, OFFSET 64, HIDDEN 128 | `harpor/agent/lidar_geometry.py` | per-return flags |
| `BLOCKING` | BOUNDARY, MIXED, CONF_LOW, EXCLUDED, HIDDEN (182) | `harpor/agent/lidar_geometry.py` | flags that stop a return from being scored |
| `min_views`, `min_verify_views`, `min_samples` | 2, 1, 25 | `harpor/agent/lidar_geometry.py` (`BASE`) | region support |
| `grazing_deg`, `crease_deg` | 75, 35 degrees | `harpor/agent/lidar_geometry.py` (`BASE`) | grazing ray limit, surface crease |
| `coverage_tol`, `silhouette_tol` | 0.02, 0.01 | `harpor/agent/lidar_geometry.py` (`BASE`) | coverage and IoU loss allowed |
| `max_displacement_m` | 0.05 m | `harpor/agent/lidar_geometry.py` (`BASE`) | sculpt cap and see-through distance |
| `sample_cap`, `sample_grid_px` | 3,000, 6 px | `harpor/agent/lidar_geometry.py` (`BASE`) | balanced sample per view |
| `miss_error_rel` | 0.25 | `harpor/agent/lidar_geometry.py` (`BASE`) | a miss as a share of the original's diagonal |
| `region_min_share` | 0.005 | `harpor/agent/lidar_geometry.py` (`BASE`) | smallest surface or region |
| `pose_tol_deg`, `pose_tol_rel` | 2 degrees, 0.02 | `harpor/agent/lidar_geometry.py` (`BASE`) | one viewpoint |
| `silhouette_px`, `correspondences` | 256 px, 1,500 | `harpor/agent/lidar_geometry.py` (`BASE`) | silhouette size, correspondences per region |
| `PROFILES["synthetic"]` | range 0.002, endpoint 0.004, legend 0.02 m | `harpor/agent/lidar_geometry.py` | calibrated test profile |
| `PROFILES["livox"]` | range 0.010, endpoint 0.025, legend 0.05 m | `harpor/agent/lidar_geometry.py` | calibrated Livox profile (2026-11-22, 1.4826 MAD 10.5 mm) |
| `NOMINAL` | rosbag 0.03, 0.05, 0.08 m, stray 0.02, 0.03, 0.06 m | `harpor/agent/lidar_geometry.py` | uncalibrated tolerances, other kinds 0.03, 0.05, 0.08 m |
| `LEGEND` | (180, 30, 30), (255, 255, 255), (30, 60, 200) | `harpor/agent/lidar_geometry.py` | too close, agrees, too far |
| blob share, rings | 0.7, 3 | `harpor/agent/lidar_geometry.py` (`regions`) | a blob above 0.7 of its surface makes the whole surface a region, and patch and band add 3 rings |
| ICP passes | 8 | `harpor/agent/lidar_geometry.py` (`_icp`) | diagnostic rigid fit passes, Huber weights |
| `CREASE_DEG`, `FACING_DEG` | 35, 40 degrees | `harpor/agent/bin/sculpt_math.py` | patch growth and facing limits |
| `MIN_MOVABLE` | 4 | `harpor/agent/bin/sculpt_math.py` | fewest movable vertices of a patch |
| `transition` | 0.06 of the patch size | `harpor/agent/bin/sculpt_math.py` | plane falloff, and the push uses 2.5 times it |
| correspondences minimum | 10 | `harpor/agent/bin/sculpt_math.py` | fewest correspondences of a pass |
| cap | least of 0.05 m, 1.5 times p95 discrepancy, 0.25 patch size | `harpor/agent/bin/sculpt_math.py` | largest vertex move per pass |
| `--strength` default | 1.0 | `harpor/agent/bin/lidar_sculpt.py` | share of the measured correction |
| `TIMEOUT_S`, `PER_JOINT_S` | 600 s, 60 s | `harpor/agent/physics_review.py` | judge's MuJoCo run, plus per moving joint past the fourth |
| judge attempts | 2 | `harpor/agent/physics_review.py` | requests per judgment |
| text caps | reason 2,000, why and repair 1,000 characters | `harpor/agent/physics_review.py` | parse limits |
| image sizes | photo at most 400 px high, JPEG long side at most 2,400 px | `harpor/agent/physics_review.py` | judge image |
| `SECTORS` | 36 | `harpor/agent/wheels.py` | sectors around the axle |
| `FIT_TOL` | 0.1 r | `harpor/agent/wheels.py` | outlier distance of the circle and tilt fits |
| `NEAR_S`, `NEAR_D` | 0.04 r, 0.1 r | `harpor/agent/wheels.py` | round-shape window (cells of half that size, 2 cells each way) |
| `COVER` | 0.6 (22 of 36 sectors) | `harpor/agent/wheels.py` | sectors that make a cell round |
| `INNER`, `R_OUT` | 0.4 r, 1.05 r | `harpor/agent/wheels.py` | hub limit and outer limit |
| `RIM`, `EDGE` | 0.6 r, 0.1 of the width | `harpor/agent/wheels.py` | elsewhere surface limits |
| `SHORT`, `RIM_FIT` | 0.9 r, 0.85 r | `harpor/agent/wheels.py` | short sector, start of the tread |
| `TILT_DEG`, `OFF_CENTRE` | 5 degrees, 0.05 r | `harpor/agent/wheels.py` | axis tilt and offset limits |
| `EXTRA`, `ELSEWHERE` | 0.08, 0.02 | `harpor/agent/wheels.py` | extra surface and elsewhere share limits |
| `MIN_VERTICES`, `SAMPLES` | 50, 20,000 | `harpor/agent/wheels.py` | smallest wheel, surface samples |
| `MAX_HOLE` | 0.2 | `harpor/agent/tools.py` | lid on holes up to this share of a link's diagonal (owner, 2026-11-26) |
| `SAMPLES`, `DEPTH_TOLERANCE`, `THIN_TOLERANCE` | 2,000, 0.005, 0.25 | `harpor/agent/tools.py` | penetration samples and tolerances |
| `SIMULATE_TIMEOUT_S`, `SIMULATE_MIN_S` | 270 s, 30 s | `harpor/agent/tools.py` | `simulate` as a whole, and least time of its check |
| `MAX_SIMULATE_ROWS`, `MAX_SIMULATE_FINDINGS` | 8, 6 | `harpor/agent/tools.py` | rows that `simulate` prints |
| `MAX_READ_BYTES` | 2 GiB | `harpor/agent/tools.py` | largest file `read_file` reads |
| `LIDAR_WORSE` | "the host's LiDAR check found it worse than the original on reserved returns" | `harpor/agent/controller.py` | ineligibility reason |

## Commands

| Command | Runs in | What it does |
|---|---|---|
| `lidar_sculpt --receipt R --patch L1 --op plane` (or `--op push`, `--strength S`) | agent's container | one bounded LiDAR edit of `/work/candidate.blend` |
| `blender -b --factory-startup --disable-autoexec /work/candidate.blend --python-exit-code 1 --python lidar_sculpt.py -- ARGS` | agent's container | what the `lidar_sculpt` wrapper runs |
| `$HARPOR_MUJOCO -m harpor.physics.sim_check --glb model.glb --out sim --asset-sha SHA --intervals intervals.json [--summary FILE]` | `envs/mujoco` | joint execution of the host check |
| `$HARPOR_MUJOCO -m harpor.physics.supervise --glb G --materials S/control/physics --out DIR --asset-sha SHA --intervals FILE` | `envs/mujoco` | the judge's settling and joint frames |
| `simulate` | agent's container, through the tool server | export plus `validate.check` without pinning, off the clock |

## Terms

| Term | Meaning |
|---|---|
| host check | `validate.check`: the host's report of one candidate GLB |
| finding | `{code, requirement, link, measured, expected, why}`, with `counts` for LiDAR and `wheel_gap` |
| counts | whether a finding decides the outcome: `surface_*` never, others unless `counts` is false |
| report only | a finding that does not count |
| scope | local (repair), structural (replan) or none (no agent action helps) |
| inconclusive code | a code in `INCONCLUSIVE`: the test could not be done |
| record | a requirement's assessed entry with measured values, findings and outcome |
| reserve | the link name that `add_part` can create for a part that the split did not find |
| carrier | the link whose motion a link has |
| neighbour | a link that the moving links are joined to |
| fused neighbour | a neighbour with at most 5% of the moving samples deep inside it at rest |
| reference | a joint's own limits at this check |
| widest | the larger of the limit span and the pinned span |
| floor | the retained span: max(0.2 widest, 10 degrees or the slide tolerance) |
| achieved interval | the first clear interval of the clearance sweep |
| reduced | a span between 0.2 of its target and the target, which meets the requirement |
| trajectory | MuJoCo states of a requirement's link for this candidate's sha256 |
| native area | original faces with UV area (or no UVs), without caps |
| cap | an original face with UV area under 1e-12, a face of a cut |
| retained, modified, deleted, unresolved, added, present | the surface shares |
| counterpart | the candidate face that stands for a near unmatched original face |
| lost region | a box in frame W around connected deleted faces |
| eligible return | IN_MASK and no blocking flag |
| fitting returns | kept returns of the fitting viewpoint groups, given to the agent |
| reserved returns | kept returns of every third viewpoint group, kept by the host |
| viewpoint group | views with overlapping windows, a shared scan or nearly the same pose |
| usable ray | kept, front-facing hit, under 75 degrees from the normal |
| signed error | distance from origin to the hit minus distance from origin to the endpoint, negative when the mesh sticks out |
| surface (LiDAR) | connected faces within 35 degrees of their neighbour and the mean normal |
| region core, patch, band | the error faces, the core plus 3 rings, and the patch plus 3 rings without the core |
| target, conflict, observation | region statuses of the baseline |
| verifiable | a target that a reserved group observes with at least 25 rays |
| common shift | a rigid fit of all fitting views explains the errors, and every target becomes an observation |
| see-through ray | a measured point more than 0.05 m beyond the original's hit |
| coverage | share of the original's solid hits that the candidate keeps |
| gain | median of reserved views' median absolute errors before minus after |
| evidence key | sha256 of the manifest's version, evidence hash, settings, groups, split and mode |
| demonstrably worse | LiDAR check regressed in sculpt mode, so the host does not deliver the candidate |
| judge | `physics_review`: the job's model judging MuJoCo frames |
| numerical finding | a finding of the judge's joint tests, or a settling warning |
| wheel | a full-turn hinge link that `mjcf.wheel_shape` accepts, seen with the up hint |
| round shape | (s, d) cells whose surface covers at least 22 of 36 sectors |
| short sector | a sector whose outline reaches under 0.9 r |

## README and code differences

- README note 5, LiDAR geometry, Modes (README.md:663-664) says that no real source has a calibrated profile, so rosbag and Stray jobs run `inspect`. The code has a calibrated `livox` profile (`harpor/agent/lidar_geometry.py:71-82`), and `harpor/webapp/lidar.py:978-983` gives it to a Livox rosbag, so such a job runs `sculpt`. The module docstring (`harpor/agent/lidar_geometry.py:26-27`) repeats the old statement.
- README note 5, Host check (README.md:738-741), says that `lidar_error` counts in sculpt mode and that every LiDAR finding in inspect is informational. The `validate` docstring (`harpor/agent/validate.py:52-55`) says the same. The code gives `lidar_error` `counts=True` in every mode (`harpor/agent/lidar_geometry.py:1044-1049`), so a scorer failure fails an inspect round too.
- README note 5 (README.md:741-742) binds the cached report to the GLB's sha256, the original's, the evidence key and the version. The key also holds `lidar_mode` (`harpor/agent/validate.py:424-425`), and an articulation's cache also needs `floors_hold` on `ranges.json` (`harpor/agent/validate.py:427-428`).
- README note 5, Surface check (README.md:639) says a matched face is retained or modified. The code adds `unresolved` for matched faces without UVs in the original and no other change (`harpor/agent/surface.py:354-356`).
- README note 10 (README.md:2179-2180) says a judge without a verdict leaves the round inconclusive. The code adds `physics_unassessed`, sets the outcome to `fail` with scope none, so no further round follows (`harpor/agent/physics_review.py:283-289`, `harpor/agent/controller.py:755`).
- README note 10, Wheel test (README.md:2278) says good wheels are at most 5.8% off the round shape. The comment of `EXTRA` says up to 4.2% (`harpor/agent/wheels.py:55`).
- README note 5, Review (README.md:710) says the review prints one line per region. `tools.py:1269` prints up to 8 LiDAR lines, which also hold alignment and unobserved-surface lines (`harpor/agent/lidar_geometry.py:845-862`).
- README note 5, Rounds (README.md:596-597) gives `complete` or `unchanged` as the verdicts that avoid `not_finished`. In an articulation only `articulated` does (`harpor/agent/validate.py:138`).

## Open questions

- `SCOPE` lists `binding_mismatch` (`harpor/agent/validate.py:127`), but no code produces that code.
- `validate.failed` ignores a wheel-check fault (`harpor/agent/validate.py:387-390`), so a report whose `wheels` is `{error}` is cached. It is unclear whether that is intended.
- `controller.check_checkpoints` (`harpor/agent/controller.py:872-885`) runs `validate.check` without the judge, so a checkpoint of an articulation in sculpt mode gets no physics review.
- `baseline.npz` saves `use` before the alignment exclusion (`harpor/agent/lidar_geometry.py:779-795`), so `_evaluate` still judges the reserved rays of an excluded view. It is unclear whether that is intended.
- `summary_lines` names every excluded view, reserved ones included (`harpor/agent/lidar_geometry.py:858-859`), while `agent_summary` hides reserved ones (line 841). The review output can show the index of a reserved view.
- The `lidar_sculpt` wrapper calls `blender` from `PATH`. This chapter's files do not show which sandboxes provide it. The README reports a run in the agent image on ICE.
- `validate.reduced` uses `MIN_HINGE` for any joint type. Only revolute requirements carry `min_span` (`harpor/parts/stage.py:197-198`), so a slide never reaches it.
