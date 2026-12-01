# Glossary

This appendix explains the terms that the chapters use. A term in a monospaced font is a name in the code.

| Term | Meaning | Ch. |
|---|---|---|
| 360 video | the `turntable` stage output, one loop of the object turning | 12 |
| achieved interval | the first clear interval of the clearance sweep | 9 |
| agent's copy | `work/exports/NNN.glb`; checkpoint, finish and the controller test it against the logged hash | 8 |
| allowlist | `server.ALLOW`, the paths that the file route serves | 12 |
| alpha-expansion | graph-cut method of vote.regions; one minimum cut per label move | 10 |
| analysis | the `topics` and `frames` stages, run at once in a thread of their own | 12 |
| anchor, view 0 | the first view of the run; its camera frame is W | 4 and 5 |
| articulated job | a job with job.json articulated true; adds the propose and parts stages and the articulation session | 10 |
| articulation | session mode that gives the parts of `parts.glb` their joints | 7 |
| base | the part that does not move; root of the part tree; joint fixed, count 1 | 10 |
| base mask | union of the kept base instances of one view | 10 |
| black frame | the stand-in for an undecodable bag message | 4 and 5 |
| build | the stages from `extract` to `package`, run one job at a time by the worker thread | 12 |
| build round | the first round of a session | 7 |
| busy | a job in analyzing, queued or running | 12 |
| `camera_axes_from` | rule that decided the camera frame's axes: name, tf, default, or calibration | 6 |
| `camera_info topic` | the image topic without its image segments, plus `camera_info` | 4 and 5 |
| candidate | the sharpest well-exposed frame of a time bin | 4 and 5 |
| canonical Blender frame | the frame of `run/canonical.glb` after Blender's stock glTF import, in canonical units | 11 |
| canonical frame | the z-up frame of the mesh that SAM 3D and MV-SAM3D generate | 2 and 3 |
| cap | an original face with UV area under 1e-12, a face of a cut | 9 |
| cap face | a face that closes a cut hole: material 0, flat, one UV for all corners | 8 |
| Card | The gallery's link to one demo, with the poster, the title and two short facts | 13 |
| carrier | the link whose motion a link shares (itself for the root and moving children) | 8 |
| check image | lidar/check/<view>.jpg with points colored by r over s | 6 |
| clay | the gray override material of `--clay` | 8 |
| Clean zip | The job's `results.zip` packed again with key shapes and machine paths taken out of its text members | 13 |
| cluster | instances of one prompt from different views that stand for one physical part | 10 |
| common shift | a rigid fit of all fitting views explains the errors, and every target becomes an observation | 9 |
| Comparison set | The `diff` and `da3` nodes of a LiDAR points file, for Compare with DA3 | 13 |
| compute capability | the NVIDIA GPU generation number; HARPOR supports 8.0 to 9.0 | 2 and 3 |
| consistency | the smaller of the into and out shares of reprojected masked points | 4 and 5 |
| control folder | `S/control`, host only: events, clock record, host copies | 8 |
| ControlMaster | an SSH master connection that later ssh commands reuse through a socket file | 2 and 3 |
| counterpart | the candidate face that stands for a near unmatched original face | 9 |
| counts | whether a finding decides the outcome: `surface_*` never, others unless `counts` is false | 9 |
| coverage | share of the original's solid hits that the candidate keeps | 9 |
| coverage radius | largest angle from a usable view to its nearest pick | 4 and 5 |
| cursor | the (stage, byte offset, start time) of the event stream | 12 |
| cut edge | an edge between faces of different parts or tags, marked in `harpor_seam` | 8 |
| D | the diagonal of the GLB's bounding box in `sim_check` | 11 |
| `da3_output.npz` | depth, conf (N, h, w); pointmaps (N, h, w, 3); pointmaps_sam3d (N, 3, h, w); extrinsics (N, 3, 4); intrinsics (N, 3, 3); image_files; process_res | 4 and 5 |
| data folder | `HARPOR_DATA` on the docker host, mounted at `/data`: caches, weights, runs, tmp, home | 2 and 3 |
| deliverable | the GLB that the session hands to physics | 7 |
| Demo | A finished job that the site's owner picked, kept as a folder in the demos folder | 13 |
| demonstrably worse | LiDAR check regressed in sculpt mode, so the host does not deliver the candidate | 9 |
| Demos folder | The folder of the demos, from `WEBAPP_DEMOS` or the `--demos` and `--out` options | 13 |
| detail rig | the close-up cameras of `review --detail` | 8 |
| done marker | the file whose presence (or content) makes `steps.done` true | 12 |
| edge coordinates | the crop box units of `crop_intrinsics`, in which pixel i covers [i, i + 1) | 2 and 3 |
| edit-list trap | Stray's `rgb.mp4` hides frame 0 behind its edit list | 4 and 5 |
| eligible | a stored candidate that is intact, valid, of the right size and not LiDAR-worse | 7 |
| eligible return | IN_MASK and no blocking flag | 9 |
| events log | `S/control/events.jsonl`, the trusted record of what the helpers did | 7 |
| evidence key | sha256 of the manifest's version, evidence hash, settings, groups, split and mode | 9 |
| excluded pair | two links whose contacts the model turns off | 11 |
| export cache | reuse of the newest export when the .blend hash and both copies are unchanged | 8 |
| face-index map | render of the face index at each pixel (render.face_ids), −1 for none | 10 |
| face-on view | a view within 25° of a side normal of a long object | 4 and 5 |
| fallback order | `finish` GLB, newest valid checkpoint, newest valid export, unchanged original | 7 |
| `fallback_original` | the source and verdict of the unchanged original as deliverable | 7 |
| finding | `{code, requirement, link, measured, expected, why}`, with `counts` for LiDAR and `wheel_gap` | 9 |
| First tab | The tab that a status shows when the user picked none | 13 |
| fitting returns | kept returns of the fitting viewpoint groups, given to the agent | 9 |
| fixed base | root joint with parent world and type fixed | 10 |
| floor | the retained span: max(0.2 widest, 10 degrees or the slide tolerance) | 9 |
| fold limit | where the distortion curve stops increasing; points beyond it are dropped | 6 |
| footprint | the vertices seen from above; its minimum-area rectangle sets x | 11 |
| frame S | the gravity-aligned frame of `harpor.physics.align`: z up, footprint centered, bottom at z = 0, long side on x | 2 and 3 |
| frame W | the OpenCV camera frame of input view 0: x right, y down, z forward, origin at its optical center, in DA3 units treated as meters | 2 and 3 |
| free hinge | a hinge whose range spans a full turn; the exports let it turn freely | 11 |
| `front_rel` | share of eroded-mask rays (z-buffer kept) that stay in front of the surface over their span | 6 |
| full turn | revolute joint with a range of at least 2 pi − 0.01 rad: wheel or caster swivel, no limit in exports | 10 |
| fused neighbour | a neighbour with at most 5% of the moving samples deep inside it at rest | 9 |
| G`, root folder | `HARPOR_ROOT`, by default `~/harpor`: envs, clones, weights, SIF, caches, job folders | 2 and 3 |
| gain | median of reserved views' median absolute errors before minus after | 9 |
| gated model | a Hugging Face model that needs granted access and a token: `facebook/sam3`, `facebook/sam-3d-objects` | 2 and 3 |
| `glb_rule` | the reason why physics uses its GLB, in `physics/up.json` | 11 |
| `glTF axes` | the y-up axes of a GLB file; (x, y, z)_W = (x, -z, y)_glTF | 2 and 3 |
| guard | a reason that fails a stage even after exit code 0 (`steps.guard`) | 12 |
| guardian | the process of `docker_guard.py` that removes a docker container after its `docker run` ends | 7 |
| header clock, log clock | frame times from `header.stamp` or from the recorder's log time | 4 and 5 |
| held faces | faces with at least half of their visible pixels in a view inside an instance | 10 |
| helper | one of the nine commands that the agent calls by name and that run on the host | 8 |
| helper commands | the commands that the agent calls by name; all but `lidar_sculpt` run on the host | 7 |
| holder | the nearest ancestor glTF node of a link that holds a mesh | 8 |
| host check | `validate.check`: the host's report of one candidate GLB | 9 |
| host's copy | `control/exports/NNN.glb`, the bytes that Blender wrote; reviews and simulate read it | 8 |
| hull inertial | a link inertial from its hulls filled at the median density | 11 |
| image budget | 100 images and 24 MB of base64 per Claude session | 7 |
| inconclusive code | a code in `INCONCLUSIVE`: the test could not be done | 9 |
| instance | one object that SAM 3 finds for the prompt in a photo | 4 and 5 |
| job folder (J) | `RUNS/<job_id>/`, the folder of one job | 12 |
| job id | `YYYYmmdd-HHMMSS-<6 hex>` | 12 |
| joint spec | extras.harpor_joint on a child node: version, frame, parent, type, origin, axis, lower, upper | 10 |
| judge | `physics_review`: the job's model judging MuJoCo frames | 9 |
| k (turns) | counterclockwise quarter turns that make a Stray capture's frames upright | 6 |
| Key field | The second API key field that shows next to the button that needs the key | 13 |
| Key shape | Text that looks like an API key: `sk-` and a long run of key characters | 13 |
| key wrapper | the shell in the Codex container that copies `OPENAI_API_KEY` to `CODEX_API_KEY` | 7 |
| `key_found_in` | the session files that the agent result says hold the key | 12 |
| `key_ok` | job.json flag: the Runner holds a key for the job's agent | 12 |
| keyed stage | a stage that takes the API key: `agent`, `estimate`, and `propose` in a VLM parts mode | 12 |
| last point | the latest point time of a scan, ignoring one bad time beyond 2 x p99 − p1 | 6 |
| link | a visible mesh object of the scene, a mesh node of the GLB | 8 |
| link GLB | one mesh node of an aligned GLB, written as its own rigid GLB | 11 |
| lock | a view whose s is another surface's (a wall behind the object); front_rel catches it | 6 |
| login token | 32 random bytes in URL-safe text; `/?token=T` turns it into the login cookie | 2 and 3 |
| loose link | a link without a joint that is not the root; welded to its holder or the root | 8 |
| lost region | a box in frame W around connected deleted faces | 9 |
| Machine path | An absolute path under a home, scratch, storage or temporary folder | 13 |
| mean IoU | mean over the views of the silhouette and mask intersection over union | 4 and 5 |
| measured returns | per-view LiDAR endpoints kept for the agent's geometry check (J/lidar/geometry) | 6 |
| Mesh fit | The Inputs toggle that shows `run/overlay_<i>.png` in place of each view's photo | 13 |
| metric scale s | one factor that brings DA3's depth, point maps and camera translations to meters; applied in select | 6 |
| native area | original faces with UV area (or no UVs), without caps | 9 |
| natural order | digit-only names by number first, then the others alphabetically | 4 and 5 |
| neighbour | a link that the moving links are joined to | 9 |
| `NO_KEY` | the warning of a job that reached a keyed stage without a key | 12 |
| numerical finding | a finding of the judge's joint tests, or a settling warning | 9 |
| object center | median of the confident masked DA3 points of the consistent views | 4 and 5 |
| occupied voxel | a voxel of the filled voxelization of a mesh | 11 |
| off the clock | time that moves the deadline: exports and simulate's host check, capped per run and at 600 s per round | 8 |
| off-clock time | export and `simulate` time, which moves the deadline (at most 600 s per round) | 7 |
| optional stage | a stage whose failure only warns: `turntable` | 12 |
| part list, proposal | run/proposal.json: the base and the moving parts with parent, joint, count, hint, and requirements | 10 |
| parts mode | vlm, vlm_edit or user: who lists the parts | 10 |
| passes | number of follow_rays passes, each from the previous s_i (at most 3) | 6 |
| Phase | The status group that the tabs follow; analyzing, queued and running count as one | 13 |
| pick | one round's GLB from the fallback order | 7 |
| piece | connected faces of one label through shared edges | 10 |
| pixel center convention | pixel centers at integer coordinates; an image of width w spans -0.5 to w - 0.5 | 2 and 3 |
| Placeholder | A title in `placeholders.json` that shows as a "Coming soon" card that opens nothing | 13 |
| planning round | a round of kind replan, in which every helper refuses to run | 8 |
| planning round (`replan`) | an articulation round of 300 s that only writes `plan.md`; every helper is refused | 7 |
| point window | ±half the scan period, 50 to 100 ms, around the camera stamp, for per-point times | 6 |
| pool | the candidate frames plus the snapped manual picks, written by `extract` | 4 and 5 |
| pool folder, run folder | `J/pool` with all masked views, `J/run` with the chosen views | 4 and 5 |
| pool name | `f<idx:05d>`, the name of a pool frame | 4 and 5 |
| prediction set | VoMP's voxel centers in W with E, nu and rho | 11 |
| preview stride | step between frames kept in `preview.mp4` | 4 and 5 |
| Private guard | The tests that keep private names, key shapes and machine paths out of a demo | 13 |
| profile | "livox" for a Livox sensor, else null; picks the agent's calibrated profile | 6 |
| prompt | a part's name in the proposal, which is also the SAM 3 text prompt | 10 |
| Prompt 2 convention | the glTF-to-W rule of the GATOR paper's Prompt 2, also Blender's stock glTF import | 2 and 3 |
| PyTorch3D camera axes | x left, y up, z forward; times (-1, -1, 1) gives OpenCV axes | 2 and 3 |
| quality q | product of the score, area, truncated, sharp and clipped terms | 4 and 5 |
| raised wheel | a round wheel whose axle lies over 1.15 radii above the object's lowest point | 11 |
| ray hit | where a LiDAR ray first meets s x DA3's depth without crossing an edge | 6 |
| reach | faces a part can take where no view sees them: its grown oriented box | 10 |
| read span | half width of a frame's log-time read window: max(0.4 s, window + period + 0.2 s), period capped at 0.5 s | 6 |
| receipt | the ID of a review (`r...`) or articulation review (`a...`) | 7 |
| record | a requirement's assessed entry with measured values, findings and outcome | 9 |
| rectified topic | a topic named with `rect`, or with all-zero distortion in its camera_info | 4 and 5 |
| reduced | a span between 0.2 of its target and the target, which meets the requirement | 9 |
| reference | a joint's own limits at this check | 9 |
| reference up | the mean up of all DA3 cameras, in view 0's camera frame | 11 |
| refinement | session mode that repairs `posed.glb` | 7 |
| refusal fallback | the API's server-side handover of a declined turn to a fallback model | 7 |
| region core, patch, band | the error faces, the core plus 3 rings, and the patch plus 3 rings without the core | 9 |
| relative sharpness (`rel`) | Laplacian variance over the median of the frames within 0.5 s | 4 and 5 |
| repair round | a later round that fixes the findings of the last check (450 s) | 7 |
| report only | a finding that does not count | 9 |
| requirement | what a moving part must do: part, joint, text, range, source; expanded to records in parts.json | 10 |
| research-only | the status that the SAM License and the CC BY-NC 4.0 DA3 weights give HARPOR | 2 and 3 |
| reserve | the name of a link that add_part can create for a part the split did not find | 8 |
| reserved returns | kept returns of every third viewpoint group, kept by the host | 9 |
| retained, modified, deleted, unresolved, added, present | the surface shares | 9 |
| reuse rule | `start_slurm.sh` reuses a server only when `webapp.json` names the job and one of its nodes and the server answers 401 | 2 and 3 |
| review | the status of a job that waits for the user | 12 |
| round | one agent process with its own tool server, budget and deadline | 7 |
| round shape | (s, d) cells whose surface covers at least 22 of 36 sectors | 9 |
| row vectors | point arrays of shape (..., 3); a rotation applies as P @ R.T | 2 and 3 |
| Runner | the object in the server process that runs every stage of every job of one runs folder | 12 |
| runs folder (RUNS) | the folder of all job folders, `$G/webapp_runs` by default | 12 |
| sample | one row [u, v, z]: pixel of the upright full-size frame (centers at integers) and depth in m along the optical axis | 6 |
| sandbox | the container of the agent and of Blender: an Apptainer SIF or `docker:IMAGE` | 2 and 3 |
| scope | `structural`, `local` or `none`: what kind of round can fix a check's findings | 7 |
| scrub | replacing each API key with `[redacted API key]` in a result or evidence file | 7 |
| seam | edges where two parts meet; seam lines are the hinge-axis candidates | 10 |
| see-through ray | a measured point more than 0.05 m beyond the original's hit | 9 |
| session folder (S) | `J/agent/s`, prepared by `prepare_session` | 7 |
| settling | 3 s of the model under gravity on the floor, filmed for the judge | 11 |
| share | a face's pixels inside a label's masks over its visible pixels in the label's views | 10 |
| short sector | a sector whose outline reaches under 0.9 r | 9 |
| sibling container | a sandbox container that HARPOR's own docker container starts through the host's docker socket, from the same image | 2 and 3 |
| SIF | Singularity Image Format, the Apptainer image file `sif/harpor-agent.sif` | 2 and 3 |
| signed error | distance from origin to the hit minus distance from origin to the endpoint, negative when the mesh sticks out | 9 |
| size rule | `controller.check_size`: a delivery fails when every side is over 2 times or under 0.5 times the start GLB's side | 11 |
| skip reason | the note of a skipped stage (`steps.skip`) | 12 |
| slug | the prompt in lower case with `_` for other characters | 4 and 5 |
| snapped pick | a manual pick moved to the sharpest frame within 0.25 s | 4 and 5 |
| `spread_rel` | exp(weighted RMS of used ln s_i about ln s) − 1 | 6 |
| stage record | `{status, started, ended, returncode, note}` of one stage in job.json | 12 |
| staging | `control/staging`, where Blender writes each export before the host moves it | 8 |
| stale scale | a LiDAR scale whose calibration or estimator version no longer matches | 12 |
| stamp warning | a header stamp that is zero, goes back or repeats | 4 and 5 |
| stand-in stage | the synthetic replacement of a stage in `tests/fake_steps.py` | 2 and 3 |
| stand-in stages | `tests/fake_steps.py`, the GPU-free stages of the tests | 12 |
| start height | `start_z` (z0): the height at which the model starts above the floor | 11 |
| state | one pose of review_articulation, s0 to sK-1, every joint at lower + t (upper - lower) | 8 |
| stored candidate | a version in `S/control/candidates/vNN` | 7 |
| support | area of a cluster's held faces over the surface area | 10 |
| support plane | the plane under the object in view 0's DA3 points | 11 |
| surface (LiDAR) | connected faces within 35 degrees of their neighbour and the mean normal | 9 |
| `T_cam_lidar` | 4x4 that maps LiDAR points into the camera's optical axes (x right, y down, z forward) | 6 |
| target, conflict, observation | region statuses of the baseline | 9 |
| time base | "header" (header stamps, plus time_offset_s) or "log" (recorder log times) for matching frames and scans | 6 |
| tint | one plain material color for a link in a review | 8 |
| token gate | the middleware that needs the login cookie on every request | 12 |
| tool server | the host-side Unix socket server that runs the helper commands | 7 |
| touch pair | two links whose hulls lie within 1 mm at rest | 11 |
| tracking finding | a joint that ends a leg further than the tolerance from its target | 11 |
| trajectory | MuJoCo states of a requirement's link for this candidate's sha256 | 9 |
| trim | keeps ratios within max(3 x 1.4826 MAD, 2%) of the median (ln r, or r along rays) | 6 |
| truncated view | a view whose mask touches the 2 px image border | 4 and 5 |
| twin | a point mirrored about its ray crossing; a hit stays only when its twin lands on DA3's grid | 6 |
| typestore | the message definitions rosbags decodes with: ROS 2 Humble plus Livox | 4 and 5 |
| unstable finding | a joint past its limits by more than the tolerance, a state that is not finite, or a MuJoCo warning | 11 |
| up hint | a direction in W that picks which object axis is up | 11 |
| upright agreement | share of voting frames whose own up gives k | 4 and 5 |
| upright turn k | counterclockwise quarter turns from gravity for a Stray capture | 4 and 5 |
| usable ray | kept, front-facing hit, under 75 degrees from the normal | 9 |
| used view | a masked pool view that the user did not exclude | 4 and 5 |
| verifiable | a target that a reserved group observes with at least 25 rays | 9 |
| view direction | unit vector from the object center to a camera center | 4 and 5 |
| view status | no_mask, no_samples, few_points, scattered, candidate, then used or outlier after combine | 6 |
| viewpoint group | views with overlapping windows, a shared scan or nearly the same pose | 9 |
| w2c | OpenCV world-to-camera 4x4 matrix acting on column vectors, p_cam = R p_W + t | 2 and 3 |
| Waiting panel | A panel above the tabs that waits for the user: camera topic, review, part list, LiDAR failure | 13 |
| watchdog | the loop in `run_agent` that stops the agent at the deadline or 3 s after `finish` | 7 |
| wheel | a full-turn hinge link that `mjcf.wheel_shape` accepts, seen with the up hint | 9 |
| widest | the larger of the limit span and the pinned span | 9 |
| xdist group | a pytest-xdist mark that keeps a test file on one worker under `--dist loadgroup` | 2 and 3 |
| z-buffer | keeps points with z ≤ 1.03 x the nearest z in the 3x3 DA3 neighborhood + 0.09 m | 6 |
