# Differences between the README and the code

The README of the repository holds detailed notes on every part of HARPOR. The authors of this document compared those notes with the code on 1 December 2026. This appendix lists each place where the README, a docstring, the help page or a test name differs from the code. The chapters of this document follow the code in each case.

The line numbers refer to `README.md` and to the code files of the working tree on that date. Most differences come from changes that the code received after the README note was written, such as the articulation path and the planning round.

## Status and tests

- The README status says that the 360 video has not run on ICE (README.md:184). `results/ice_runs.md` (lines 82-86) records a rigid "globe" job with the 360 video, in which every stage passed with Blender in the new Apptainer image.
- The README lists the packages of the test environment (README.md:122). The list has no rtree, mujoco, usd-core, coacd, torch or transformers. The tests that import these packages therefore skip in such an environment, for example `tests/test_validate.py`, `tests/test_lidar_geometry.py`, `tests/test_wheel_check.py` and `tests/test_sim_check.py`.

## Notes 3 and 6: the environments and the images

- Note 3 runs `./patching/hydra` (README.md:324). `setup/sam3d.sh` (line 20) runs `python patching/hydra`.
- Note 6 says that `setup/common.sh` sets `TORCH_CUDA_ARCH_LIST` from the GPUs of the machine (README.md:909-910). Only the function `cuda_arch` does so (`setup/common.sh:20-33`), and only `setup/sam3d.sh` and `setup/vomp11.sh` call it.
- The table of note 6 lists fewer packages than the scripts install (README.md:897-903). For example, `envs/web` also gets httpx 0.28.1, trimesh 5.1.1, numpy 2.5.4, scipy 1.18.1 and pillow 12.3.0 (`setup/web.sh:7-8`). `envs/mujoco` also gets usd-core 26.8 (`setup/mujoco.sh:11`).
- `containers/harpor-agent.def` (line 4) and note 6 (README.md:917) say that the docker image installs the same tools at the same versions as the Apptainer image. The Apptainer image installs `python3` from apt (`containers/harpor-agent.def:12`). The apt list of `containers/Dockerfile` (lines 19-23) has no `python3`, while the helper wrappers in `harpor/agent/bin` start `python3`.
- The header of `setup/weights.sh` (lines 2-3) says that each download is skipped when its files exist. Only the `pipeline.yaml` of SAM 3D Objects is tested (line 32). The SAM 3, DA3 and VoMP steps call `snapshot_download` on every run (lines 44, 47 and 51-53).
- In docker, the server prints the forward line `ssh -L PORT:NODE:PORT <login node>` with the host name of the container, because the entrypoint passes `--host 0.0.0.0` (`server.py:1106-1107`, `entrypoint.sh:30`). The header of `containers/harpor-docker` (line 19) gives `ssh -L PORT:localhost:PORT`.
- `harpor/webapp/start_slurm.sh` (line 18) prints the usage name `start_ice.sh`, which is an older name of the script.
- A comment in `harpor/fileio.py` (line 50) names "the session file" among the private files of `~/.config/harpor`. No code reads a session file through `config_dir` or `read_private`.

## Note 1: coordinate frames

- The README says that the `params.npz` file of MV-SAM3D gives the pose (README.md:239). HARPOR writes the pose to `run/pose.json` and never writes or reads `params.npz` (`harpor/stage_a/mvsam3d.py:195-200`, 424).

## Note 4: MV-SAM3D

- The README names the script `runs/mvsam3d_example/cmd.sh` with `STEPS="sam3d place"` (README.md:383-384). The working tree has no `runs/` folder.
- The README says that `select` leaves out the frames that cut a long object off (README.md:423-424). The code leaves out a truncated view only when at least one used view is face-on (`harpor/webapp/views.py:469`, 495). A long footprint alone is not enough.
- The README says that `cameras()` scales K from the 504 px of DA3 (README.md:391-392). The code scales K from the shape of the DA3 depth array, whatever size DA3 returns for `--process-res` (`harpor/stage_a/mvsam3d.py:212-221`).

## Note 5: the agent stage

### Rounds, ranks and evidence

- The README ranks a candidate by three terms: the round passed, the GLB did not come from an export, and the later version (README.md:611-614). The code ranks by six terms (`RANK`, `controller.py:92-93`, 972-979). The terms are the round pass, the required requirements that pass and the LiDAR regions resolved. The other terms are the LiDAR gain, a source that is not an export, and the version. README note 10 lists the six terms correctly (README.md:2189-2190).
- The README calls a candidate eligible when its sha256 holds and it passes `check_glb` and `check_size` (README.md:611). The code also makes a candidate ineligible when its LiDAR check found it worse in the `sculpt` mode (`controller.py:982-996`).
- The README says that there is one prompt, the refinement prompt of the paper (README.md:545). The code has four prompt files: refinement, articulation, repair and replan (`prompts/__init__.py:7`, 20).
- The README lists the keys of `evidence.json` as `version`, `object`, `diagonal_m`, `candidates`, `rounds` and `selected` (README.md:627-629). The code also writes `requirements` and `lidar` (`evidence.py:127-130`).
- The README says that a round keeps only the code, the measured value and the expected value of each finding (README.md:622). The code also keeps `requirement` and `link` (`controller.py:86`, 941).
- The README gives two round kinds, a build of 900 s and a repair of 450 s (README.md:577-585). The README gives at most 1,800 s in a session. The code adds a planning round of 300 s (`controller.py:81`, 748-761) and an articulation build of 1,500 s (`agent_step.py:74`). An articulation can therefore use 2,700 s.
- The README gives the budget B in the time-left line as 900 s for a build and 450 s for a repair (README.md:848-849). The articulation build has 1,500 s, and a planning round has 300 s, in which every helper refuses to run (`tools.py:331-334`, 1452-1454).
- The README says that an unchanged pick is stored (README.md:591-592). In an articulation, the code does not store an `unchanged` pick (`controller.py:827-828`).
- The README says that a round gives `not_finished` when the verdict is not `complete` or `unchanged` (README.md:596-597). In an articulation only the verdict `articulated` finishes a round, so `unchanged` also gives `not_finished` (`validate.py:138`, 685-687).
- The README says that only `no_candidate`, `not_finished` and `validation_error` count (README.md:606). In the LiDAR `sculpt` mode, `lidar_target`, `lidar_regression` and `lidar_error` also count (`validate.py:594-600`).

### The host check and the LiDAR geometry

- The README says that no real source has a calibrated LiDAR profile, so rosbag and Stray jobs run `inspect` (README.md:663-664). The code has a calibrated `livox` profile (`lidar_geometry.py:71-82`). `harpor/webapp/lidar.py:978-983` gives that profile to a rosbag whose topic, frame or message type names Livox, so such a job can run `sculpt`. The docstring of `lidar_geometry.py` (lines 26-27) repeats the older statement.
- The README says that `lidar_error` counts only in the `sculpt` mode, and that every LiDAR finding of `inspect` is informational (README.md:738-741). The docstring of `validate.py` (lines 52-55) says the same. The code gives `lidar_error` `counts=True` in every mode (`lidar_geometry.py:1044-1049`), so a scorer failure also fails an `inspect` round.
- The README binds the cached report to the sha256 of the GLB, the sha256 of the original, the evidence key and the version (README.md:741-742). The cache key also holds `lidar_mode` (`validate.py:424-425`). An articulation's cached report also needs `floors_hold` on `ranges.json` (`validate.py:427-428`).
- The README says that a matched face is retained or modified (README.md:639). The code adds the state `unresolved` for a matched face that has no UVs in the original and no other change (`surface.py:354-356`).
- The README says that the review prints one line per region (README.md:710). The code prints up to 8 LiDAR lines, which can also hold alignment lines and lines on the unobserved surface (`tools.py:1269`, `lidar_geometry.py:845-862`).

### The helpers, the sandbox and the agents

- The README lists four helpers: `export_glb`, `review`, `checkpoint` and `finish` (README.md:462-467). The tool server accepts nine commands (`server.py:27-28`). The events also include `joint`, `part`, `faces_moved`, `review_articulation`, `simulate_started`, `simulate_done` and `round_start`.
- The README says that the export time moves the deadline by at most 600 s (README.md:519-521). The README also says that only the newest unfinished export can pause the clock. The 600 s cap covers the export time and the `simulate` time of a round together (`tools.py:90-92`). The newest unfinished export or `simulate` check pauses the clock (`controller.py:389-412`).
- The README says that the controller runs the agent once per object in its own Apptainer container (README.md:435-436). A web app session runs one agent per round, the Claude loop runs on the host, and the sandbox can also be docker (`controller.py:177-233`, 1109-1151).
- The README gives the docker command as `docker run --rm --init --gpus all --user UID:GID` (README.md:780). The code also passes `--entrypoint=` and `--label harpor.sandbox=1` (`controller.py:108`).
- The README gives the Claude exit codes 0, 2, 3 and 130 (README.md:843-844). The code also exits with 1, end reason `error`, on any other exception (`claude_agent.py:43`, 986-988).
- The README gives the effort as xhigh from the controller and the web app (README.md:829-830). The web app runs Claude Fable 5.2 at `high`, and the effort of the job replaces either default (`agent_step.py:69`, 243). The Fable paragraph of the README (README.md:858) agrees with the code.

## Note 7: physical properties

- The README gives the job order `sam3d`, `vomp`, `place`, `agent`, `align`, `estimate`, `mjcf`, `usd`, `urdf` (README.md:936). The code also has `propose` and `parts` between `place` and `agent`, and `turntable` and `package` after `urdf` (`steps.py:67-68`).
- The README says that the friction request runs at the effort high (README.md:955-956). The code passes the effort of the job when `job.json` sets one (`steps.py:281`, `estimate_step.py:138-155`). High is only the default, and `max` becomes `xhigh` for GPT-6.2-Astra (`vlm.py:131-133`).
- The README says that the MJCF step compiles the scene and checks the mass and the inertia of the body (README.md:1018). The code only records the compiled values of the root body in `mjcf.json` key `compiled`, and it compares nothing (`mjcf.py:734-753`).
- The README says that every model is one rigid body, and it describes a URDF with one link (README.md:1045-1050). For a GLB with joints, the code writes one body, link or Xform per part (`mjcf.py:594-682`, `usd.py:231-304`, `urdf.py:166-204`). README note 10 describes this correctly (README.md:2193-2197).
- The README says that a primitive without a texture gets the mean vertex color (README.md:1040-1041). The code takes `baseColorFactor` first, then the mean vertex color for a vertex-colored primitive without a factor, and else white (`usd.py:317-321`, `mjcf.py:243-248`).
- The README says that headless rendering on Linux uses `MUJOCO_GL=egl` by default (README.md:982). The code sets the variable only for the `supervise` subprocess, and only when the variable is not set (`physics_review.py:229-230`).

## Note 8: the web app

- The README says that the app takes one rigid object (README.md:1073). The code also builds articulated objects (`steps.py:153-156`, `jobs.py:209-239`).
- The stage list of the README has no `propose` and no `parts` (README.md:1074-1080). The code puts both between `place` and `agent` (`steps.py:67-68`). The list of GPU stages also has no `parts` (README.md:1080-1081), but the code includes it (`steps.py:69`).
- The README says that the `agent` and `estimate` stages take the API key (README.md:1081, 1445). The code also gives the key to `propose` when the part list comes from the job's model (`steps.py:210-215`).
- The route list of the README has no `GET` and `POST /api/jobs/{id}/parts` (README.md:1085-1089). The server has both (`server.py:888-920`).
- The start body of the README has no `effort`, `articulated`, `parts_mode`, `parts`, `split`, `lidar_geometry` and `undistort` (README.md:1089-1091). The server takes all of them (`server.py:675-747`).
- The terminal settings of the README have no `--undistort`, `--lidar-geometry`, `--effort`, `--articulated`, `--parts`, `--edit-parts` and `--no-split` (README.md:1093-1097). `run.py` has all of them (`run.py:609-646`).
- The content list of `results.zip` has no `parts.glb`, `parts.json` and `proposal.json` (README.md:1468-1472). The package step adds them for an articulated job (`jobs.py:1091-1093`).
- The README says that the job folders of older versions are not supported (README.md:1224-1226). The code still reads a job without `propose` and `parts` records, with both stages as pending (`steps.py:127-134`).
- The README puts the key file under `/dev/shm` (README.md:1445). The code uses the system temporary folder where `/dev/shm` is missing, as on macOS (`jobs.py:460-462`).
- The README gives the upload limits as 20 GB and 2 GB (README.md:1134). The code uses binary units, 20 << 30 and 2 << 30 bytes, while the messages say GB (`server.py:171`, 570).
- The README says that SAM 3 masks every candidate frame, and that `prep` and `da3` run on all candidates (README.md:1183-1184). The code masks every pool frame, which in the manual mode also holds the snapped picks (`video.py:500`, `steps.py:244`).
- The README says that `select` keeps the picks at least 15 degrees apart (README.md:1189). Two fixed views, view 0 and the locked views, can stay closer, with the warning `two picks are only X deg apart` (`views.py:211-223`, 509-510).
- The README says that the legend under the top view names the dot, the star and the object (README.md:1275-1277). The caption in `index.html` (line 78) names all six marks: picked, always use, available, left out, view 0 and the object.
- The README says that the viewers show the posed mesh and the refined mesh (README.md:1291-1292). The README adds that a job with the agent off has one viewer. `app.js` (lines 1474-1480) also shows "Split parts" for an articulated job, so such a job with the agent off has two viewers.
- The README says that the Downloads panel shows "Files show when the build stops." while a job runs (README.md:1255-1257). `app.js` (line 1678) shows that text only for a queued or running job. An analyzing job shows "No files yet.".
- The README says that with `--no-demos` the demo checks and the private-data checks still apply (README.md:1435-1436). With `--no-demos`, `site.py` (line 146) passes no folder, so no demo is loaded or tested.

## Note 9: the metric scale from LiDAR

- The README gives the cache version of a bag as 7 (README.md:1671). The code has 8 (`lidar.py:60`). Line 2072 of the README agrees with the code.
- The README gives the cache version of a Stray capture as 6 (README.md:1679, 1744). The code has 7 (`lidar.py:60`).
- The README lists only the command `python -m harpor.webapp.lidar scale` (README.md:2076-2079). The code also has `geometry --job J`, which keeps the returns of an older job without a new scale (`lidar.py:1148-1190`). The README says that a rerun of the `lidar` and `select` stages upgrades an older job (README.md:2073-2074), and this command is a second way.
- The README says that `lidar_scale.estimate` gives the version of the estimator that ran (README.md:2005-2007). The record of the stage takes the version from the kind of the job and ignores the version of the estimate (`lidar.py:1066`). Both agree in practice, because the stage always passes rays for a bag (`lidar.py:1118-1121`).
- The README says that the coverage fails when fewer than 3 views have at least 30 valid points (README.md:1948). The code counts the `candidate` and `scattered` views (`lidar_scale.py:679`). A view that the free-space rule scatters can have fewer than 30 valid points (`lidar_scale.py:624-628`).

## Note 10: articulated objects

- The docstrings of `harpor/parts/vote.py` (line 14) and `harpor/agent/blender/split_parts.py` (lines 7-8) point to "README note 10, step 3 (Vote)" and "step 4". README note 10 has no numbered steps, so the vote rules and the split steps exist only in the code.
- The README says that a part that no view finds gets a reserve (README.md:2155-2156). The code gives a reserve to every missing copy of a moving part, which is its count minus the copies found (`stage.py:216-229`, `propose.py:191-193`). This rule also applies when the vote dropped the cluster as `dropped_small` or `unconfirmed`. A fixed part never gets a reserve, because it has no requirement.
- The README says that SAM 3 part masks run for every part (README.md:2152). The code also segments the base, first, when the list has another part (`part_masks.py:49-52`), and the vote uses the base masks (`vote.py:139-157`, 450-456).
- The README says that a judge without a verdict leaves the round inconclusive (README.md:2179-2180). The code adds `physics_unassessed` and sets the outcome to `fail` with the scope none, so no further round follows (`physics_review.py:283-289`, `controller.py:755`).
- The README says that good wheels are at most 5.8% off the round shape (README.md:2278). The comment of `EXTRA` in `wheels.py` (line 55) says up to 4.2%.
- The paragraphs "Wheels" and "Raised wheels and the push" (README.md:2210-2216, 2234-2241) describe `supervise.roll` and `supervise.HOLD_TAU`. `harpor/physics/supervise.py` has neither. The README itself records their removal on 2026-12-01 (README.md:2249-2251).

## Docstrings, prompts, the help page and tests

- `harpor/agent/codex/AGENTS.md` (line 3) tells the Codex agent that `/work` is the only folder that it can write to. The Codex container also mounts `/session` read-write (`controller.py:147-150`, 208-213).
- The docstring of `controller.run_session` (lines 1188-1195) says that `surface` is added for a refinement, and that with rounds it is the surface of the check. The code always sets `surface` to the comparison of the deliverable with `S/original.glb`, in both modes (`controller.py:1246`).
- The docstring of `harpor/parts/propose.py` (line 11) calls the default model GPT-6-Astra. The request uses `gpt-6.2-astra` (`tools.py:64`, `vlm.py:139`).
- The docstring of `harpor/parts/stage.py` (lines 25-31) lists the part keys of `parts.json` without `open_seam_edges`, which the code writes (`stage.py:317`). The docstring of `propose.py` (lines 5-6) lists the keys of the proposal without `effort`, `attempts`, `answer`, `mode`, `confirmed` and `edited`.
- The docstring of `video.py` (lines 15-17) lists the keys of `topics.json` without `lidar`, `lidar_skipped` and `tf`. The docstring also leaves out the topic keys `frame_id`, `camera_axes`, `camera_axes_from` and `tf_links` (`rosbag.py:390-399`).
- The docstring of `rosbag.py` (lines 15-16) lists four image segments that the topic namespace drops. `IMAGE_SEGMENTS` also drops `image_color`, `image_mono`, `image_rect_color` and `image_rect_mono` (`rosbag.py:49-50`).
- The docstring of `server.py` (lines 71-73) says that a run after a change of the calibration stops in review. The code stops only when the job was in review or `auto_continue` is off (`jobs.py:757-760`).
- The help page says that the queued badge can give the place of the job in the queue, such as "queued (2nd)" (`help.html:106-107`). The page shows "Waiting for GPU", and the server sends no queue position (`app.js:572-575`).
- The help page describes the job setting `lidar_geometry` (`help.html:423-427`). The start form has no control for the setting and never sends it (`app.js:1116-1123`). A job from the browser therefore keeps the stored mode, which is `inspect` for a new job (`jobs.py:165`).
- A test docstring in `tests/test_webapp_jobs.py` (lines 1870-1871) says that the articulation session gets 900 s. The same test asserts 1,500 s.
- The test `tests/test_parts_geometry.py` (line 47) is named "three parts give three pairs", but it asserts two pairs.
- The docstring of `tests/test_help_page.py` (lines 270-272) says that `tests/test_site.py` compares the headers of the three pages. `tests/test_site.py` has no such comparison.
