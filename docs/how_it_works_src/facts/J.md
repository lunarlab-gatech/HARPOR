# Facts of agent J: The web app server, the job runner and the command line

## Stage table

The stages of a job in the order that the Runner runs them (`steps.NAMES`). `topics` and `frames` form the
analysis, which runs in its own thread. The other 19 stages form the build, which one worker thread runs for one job
at a time. Part follows the overview: A reconstruction, B materials, C agent refinement, D mass, friction and export,
web the web app's own stages. `propose` and `parts` run only for an articulated job and feed the agent, so they are
listed under C.

| Stage | Part | Environment | What it does | Main outputs |
|---|---|---|---|---|
| `topics` | web | `envs/web` | lists a bag's camera and LiDAR topics, skipped for a video or a Stray capture | `frames/topics.json` |
| `frames` | web | `envs/web` | decodes the input, scores frame sharpness, keeps up to 32 candidates, writes the preview | `frames/meta.json`, `frames/thumbs/`, `frames/preview.mp4` |
| `extract` | web | `envs/web` | writes every pool frame as a PNG, optionally undistorted | `frames/pool.json`, `scene/images/` |
| `masks` | A | `envs/sam3seg` | SAM 3 masks the object in every pool frame | `scene/sam3_<slug>/sam3.json` |
| `prep` | A | `envs/sam3d` | copies the masked views at one size for DA3 and MV-SAM3D | `pool/prep.json`, `pool/input/`, `pool/masks/` |
| `da3` | A | `envs/da3` | Depth Anything 3 gives cameras and depth for all pool views | `pool/da3_output.npz` |
| `lidar` | A | `envs/web` | finds the metric scale from LiDAR or iPhone depth, only with LiDAR | `pool/lidar.json` |
| `select` | A | `envs/web` | picks 2 to 12 views and applies the scale, then can stop for review | `selection.json`, `run/` |
| `sam3d` | A | `envs/sam3d` | MV-SAM3D builds one textured mesh from the views | `run/pose.json`, `run/canonical.glb` |
| `vomp` | B | `envs/vomp11` | VoMP predicts the materials of the first mesh | `run/vomp/summary.json` |
| `place` | A | `envs/sam3d` | fits the pose and scale of the mesh in the scene | `run/placement.json`, `run/posed.glb` |
| `propose` | C | `envs/sam3d` | the job's VLM lists the parts, or the typed list is used | `run/proposal.json` |
| `parts` | C | `envs/sam3seg`, `envs/sam3d`, Blender in the sandbox | SAM 3 part masks and a face vote split the mesh into parts | `run/parts.json`, `run/parts.glb` |
| `agent` | C | `envs/sam3d`, agent sandbox | the agent refines the mesh, or gives the parts their joints | `agent/result.json`, `agent/s/` |
| `align` | D | `envs/sam3d` | turns the final mesh upright and moves the VoMP materials onto it | `physics/aligned.glb`, `physics/summary.json` |
| `estimate` | D | `envs/sam3d` | the job's model estimates the friction from photos | `estimate` in `physics/summary.json` |
| `mjcf` | D | `envs/mujoco` | writes and compiles the MuJoCo model | `physics/mjcf/` |
| `usd` | D | `envs/mujoco` | writes the USD model | `physics/usd/` |
| `urdf` | D | `envs/mujoco` | writes the URDF model | `physics/urdf/` |
| `turntable` | web | `envs/sam3d` with Blender in the sandbox, then `envs/web` | renders and encodes the optional 360 video | `turntable/turntable.mp4` |
| `package` | web | `envs/web` | zips the outputs, without files that hold the API key | `results.zip` |

## Files

| Path | Written by | Read by | Content |
|---|---|---|---|
| RUNS/.runner.json | `Runner._claim` | `Runner._claim` of a later Runner, `holder_alive`, `Runner.shutdown` | `pid`, `host`, `slurm_job`, `started`, `id` (16 hex); mode 0600 |
| J/job.json | `jobs.create_job`, `jobs.update`, `jobs.update_stage`, the Runner, the calibration routes | every route, the Runner, `steps`, `run.py` | the whole job state (chapter table); never the API key; mode 0600, indent 1, atomic replace |
| J/video/<name> | upload route through `<name>.part`, `run.py` (hard link or copy) | `frames` stage, `jobs.lidar_settings` | the uploaded input; mode 0600 |
| J/video/<name>.part | upload route, `run.py` copy | renamed to `<name>` | the upload while it streams |
| J/logs/<stage>.log | the Runner (header line), the stage process (stdout and stderr) | event stream `tick`, `jobs.progress`, `_last_line`, file route | every run of the stage, each from a line `== <stage> <YYYY-mm-dd HH:MM:SS>`; `PROGRESS x` lines |
| J/lidar/calibration/<name> | calibration route (through `.tmp_<name>`) | `lidar` and `extract` stages | the uploaded calibration, one at a time; mode 0600 in a 0700 folder |
| J/frames/meta.json | `frames` stage | start route (frame count), frames route, `preview_of` | frame times, candidates, preview record |
| J/frames/topics.json | `topics` stage | topic route, `jobs.lidar_settings`, `jobs.lidar_topic_error`, `_has_topic` | `topics`, `skipped`, `lidar`, `lidar_skipped` |
| J/frames/pool.json | `extract` stage | frames route, overrides route, `steps.done("extract")` | pool `names`, `picks` |
| J/scene/sam3_<slug>/sam3.json | `masks` stage | selection route, overrides route, `steps.guard("masks")` | the SAM 3 instances of every pool frame |
| J/selection.json | `select` stage | selection route, `preview_of` (seek), parts route (photo), `run.py` review | `ok`, `picks`, `candidates`, `anchor`, `warnings` |
| J/pool/lidar.json | `lidar` stage | `steps.done`, `steps.guard`, `lidar_compact`, `lidar_stale`, `scale_failed`, package | the scale record (`ok`, `s`, `version`, `extrinsic.calibration_sha256`) |
| J/run/placement.json | `place` stage | `steps.skip("agent")` (`check.mean_mask_iou`), package | the pose fit and its check |
| J/run/proposal.json | `propose` stage, `propose.confirm` | `steps.pause_after`, parts routes, `Runner.resume`, package | the part list, `source`, `mode`, `confirmed` |
| J/agent/result.json | `agent` stage | job route (`agent_result`), `steps.agent_glb`, `resolve`, package | the agent result with `key_found_in` |
| J/agent/evidence.json | `agent` stage | file route, package | scrubbed evidence of a session in rounds |
| J/physics/up.json | `align` stage | `turntable.source`, package | `hint`, `info`, `glb` (the GLB that physics used), `glb_rule` |
| J/physics/aligned.json | `align` stage | `turntable.source`, `steps.done("align")` | `T_s_from_w` and the aligned extents |
| J/turntable/args.json | `turntable.render` | `harpor/agent/blender/turntable.py` | `assets` [{path, matrix}], `frames_dir`, `frames` 240, `fps` 30, `panel` 720, `samples` 32, `elevation` 20 |
| J/turntable/blender.log | `turntable.run_blender` | the user | Blender's output, named in every render error |
| J/turntable/frames/NNNN.png | the Blender script | `turntable.encode` (then deleted) | 240 frames, 720 × 720 px, 8-bit RGB |
| J/turntable/render.json | `turntable.render` | `turntable.encode` | `glb`, `glb_rule`, `matrix`, `frames`, `side`, `fps`, `elevation_deg`, `render_s` |
| J/turntable/.tmp_turntable.mp4 | `turntable.encode` | renamed to `turntable.mp4` | the MP4 before its frame count is verified |
| J/turntable/turntable.mp4 | `turntable.encode` | file route, package, the page | H.264, yuv420p, 30 fps, 8 s, index first |
| J/turntable/turntable.json | `turntable.encode`, last | `steps.done("turntable")` | render.json keys plus `codec`, `pix_fmt`, `width`, `height`, `frames`, `seconds`, `bytes`, `encode_s` |
| J/.results.zip.tmp | `jobs.package` | renamed to `results.zip` | the zip while it is written |
| J/results.zip | `jobs.package` | file route (download `<job_id>_results.zip`), `run.py` | the outputs (chapter table), without files that hold the key |

## Environment variables

| Name | Default | Read by | Meaning |
|---|---|---|---|
| `HARPOR_ROOT` | `~/harpor` | `steps.config_from_env` (server, `run.py`) | the root G with `envs/`, `sif/` and the model clones |
| `WEBAPP_RUNS` | `$G/webapp_runs` | `steps.config_from_env` | the runs folder |
| `WEBAPP_DEMOS` | none | `steps.config_from_env` (server only, `run.py` sets none) | the demos folder of `/demos.html` |
| `HARPOR_SANDBOX` | none, then `$G/sif/harpor-agent.sif` | `steps.config_from_env`, `steps.command` | `docker:IMAGE` sandbox for the agent and Blender |
| `SLURM_JOB_ID` | none | `server.main` (webapp.json `slurm_job`), `Runner._claim` | the Slurm job of the server |
| `SLURMD_NODENAME` | none | `server.main` (webapp.json `slurm_node`) | the node of the server |
| `HOME` | the user's home | `fileio.config_dir` (read at each call) | where `~/.config/harpor` is |
| `OMP_NUM_THREADS` | 16 in the stage scripts | `STAGE_A_ENV`, `VOMP_ENV` | thread count of Stage A and VoMP stages |
| `PYTHONUNBUFFERED` | set to 1 | every stage process (`steps.command`) | `PROGRESS` lines reach the log at once |
| `HF_HOME` | `$G/.cache/huggingface` | set by the stage scripts | model cache |
| `TORCH_HOME` | `$G/.cache/torch` | set by `STAGE_A_ENV`, `VOMP_ENV` | torch cache |
| `TORCH_EXTENSIONS_DIR` | `$G/.cache/torch_extensions`, VoMP `$G/.cache/torch_extensions_vomp11` | set by the stage scripts | built extensions |
| `CONDA_PREFIX`, `CPATH`, `LIBRARY_PATH`, `PATH` | of `$G/envs/sam3d` | set by `STAGE_A_ENV` | the Stage A toolchain |
| `CUDA_HOME` | `$CONDA_PREFIX` of `envs/vomp11` | set by `VOMP_ENV` | CUDA of the VoMP environment |
| `HARPOR_MUJOCO` | `$G/envs/mujoco/bin/python` | set for the agent stage of an articulated job | interpreter of the host's MuJoCo check |
| `TORCH_CUDA_ARCH_LIST` | never set by a stage | nvdiffrast clears it | builds for the visible GPUs |
| `HARPOR_SSH_HOST` | none, required | `open_slurm.sh` | user@login-node of the cluster |
| `HARPOR_REMOTE_CODE` | none, required | `open_slurm.sh` | the repository on the login node |
| `HARPOR_SSH_SOCKET` | `~/.ssh/cm-harpor` | `open_slurm.sh` | the SSH ControlMaster socket |

## Private files and folders

| Path | Mode | Content |
|---|---|---|
| `~/.config/harpor/` | 0700 when `write_info` creates it, an existing folder keeps its mode | webapp.json and the key files of `run.py` |
| `~/.config/harpor/webapp.json` | 0600 | `node`, `port`, `token`, `url_path`, `slurm_job`, `slurm_node`; deleted at exit if still this server's |
| `~/.config/harpor/openai.env` | 0600, folder 0700, no symbolic link | `OPENAI_API_KEY=<key>` for `run.py --agent astra` |
| `~/.config/harpor/anthropic.env` | 0600, folder 0700, no symbolic link | `ANTHROPIC_API_KEY=<key>` for `run.py --agent opus` or `fable` |
| `/dev/shm/harpor-webapp-<uid>/` | 0700, owned by the user | the server's key folder (system temp folder without `/dev/shm`) |
| `/dev/shm/harpor-webapp-<uid>/<job_id>.env` | 0600 | one line `OPENAI_API_KEY=<key>` or `ANTHROPIC_API_KEY=<key>`, only while a keyed stage runs |
| `/dev/shm/harpor-webapp-<uid>-run-<12 hex>/` | 0700 | the key folder of `run.py` for one runs folder (SHA-256 of its path) |
| `RUNS/.runner.json` | 0600 | the holder of the runs folder |
| `J/`, `J/video/`, `J/logs/` | 0700 | the job folder |
| `J/job.json`, `J/video/<name>` | 0600 | the job state, the input |
| `J/lidar/`, `J/lidar/calibration/` | 0700 | the calibration folder |
| `J/lidar/calibration/<name>` | 0600 | the uploaded calibration |
| `$G/webapp_runs/server.log` | 0600 (umask 077 of `start_slurm.sh`) | the server output, with the login token |

## Constants

| Name | Value | File | Meaning |
|---|---|---|---|
| `COOKIE` | `harpor_webapp` | server.py | the login cookie (HttpOnly, SameSite=Strict, no expiry, no Secure) |
| login token | `secrets.token_urlsafe(32)` | server.py `main` | new at each start, about 43 characters |
| `MAX_UPLOAD` | 20 << 30 bytes (21,474,836,480) | server.py | the largest upload |
| `FREE_FACTOR` | 2.2 for `stray`, else 1.2, plus 2 << 30 bytes | server.py | free space that an upload needs |
| `MAX_CALIBRATION` | 64 << 10 bytes (65,536) | server.py | the largest calibration file |
| `PART_REASON` | 200 characters | server.py | the longest reason for a bad part list |
| part reason quotes | over 40 characters become 37 plus `...` | server.py `part_reason` | quoted values in the reason |
| `CALIBRATION_SUFFIXES` | `.yaml`, `.yml`, `.json` | server.py | calibration file kinds |
| `LIDAR_COUNTS` | views, views_with_points, views_used, outliers, scattered, few_points, no_mask, no_samples | server.py | counts of `lidar_compact` |
| `OUTPUTS` | 14 paths | server.py | the output files that the job route lists |
| `INSTANCE` | `none`, or numbers of 1 to 3 digits joined by commas | server.py | an instance override |
| name length | 1 to 200 characters | server.py | upload and calibration names |
| prompt length | 1 to 60 characters, with an ASCII letter or digit | server.py `start_job` | the object noun |
| `n_views` | 2 to 12, default 6 | server.py `start_job` | auto mode views |
| manual picks | 2 to 12 | server.py `start_job` | manual mode views |
| Content-Length | over 15 digits counts as 10^15 | server.py `content_length` | header parse |
| message cuts | 300 characters | server.py | calibration parse reason, preview error |
| SSE poll | 0.5 s | server.py `events` | look interval of the stream |
| SSE ping | after 15 s without an event | server.py `events` | comment line `: ping` |
| `read_log` limit | 1 << 16 bytes (65,536) | server.py | log text per look |
| graceful shutdown | 3 s | server.py `main` | uvicorn `timeout_graceful_shutdown` |
| thumbnail cache | `private, max-age=86400` | server.py | Cache-Control of thumbnails |
| `ID` | `\d{8}-\d{6}-[0-9a-f]{6}` | jobs.py | job id pattern |
| `KEY` | `[A-Za-z0-9_-]{1,512}` | jobs.py | API key pattern |
| `ACTIVE` | analyzing, queued, running | jobs.py | busy statuses |
| `BUILD` | extract to package, 19 stages | jobs.py | the build stages |
| `VIDEOS` | .mp4 .mov .m4v .avi .mkv .webm | jobs.py | video suffixes |
| `BAGS` | .bag .mcap .db3 | jobs.py | rosbag suffixes |
| `STRAY` | .zip | jobs.py | Stray Scanner export suffix |
| `RUNNER_FILE` | `.runner.json` | jobs.py | the holder file |
| `SLURM_ALIVE` | RUNNING, COMPLETING, CONFIGURING, SUSPENDED, STOPPED, SIGNALING | jobs.py | squeue states of a live server |
| `PARTS` | `{mode: vlm, list: [], confirmed: false}` | jobs.py | parts of a new job |
| `Runner.kill_after_s` | 10.0 s | jobs.py | SIGTERM to SIGKILL after a cancel |
| shutdown wait | kill_after_s + 5 = 15 s | jobs.py, run.py | wait for stages at exit |
| OpenAI key test | GET /v1/models, 10 s timeout | jobs.py `ask_provider` | key check request |
| Anthropic key test | models.retrieve, 20 s timeout, 1 retry | jobs.py `check_anthropic_key` | key check request |
| squeue timeout | 20 s | jobs.py `holder_alive` | Slurm query |
| ps timeout | 5 s | jobs.py `command_of` | process command line on macOS |
| `last_progress` window | 65,536 bytes | jobs.py | log tail for PROGRESS |
| `_last_line` window | 8,192 bytes, cut to 300 characters | jobs.py | failure note |
| stage poll | 0.2 s | jobs.py `_wait` | wait loop |
| `NAMES` | 21 stages | steps.py | stage order |
| `GPU` | masks, da3, sam3d, vomp, parts, agent, turntable | steps.py | GPU flag of the page |
| `OPTIONAL` | `{"turntable": "360 video"}` | steps.py | stages whose failure only warns |
| `REVIEW_AFTER` | select | steps.py | the review stop |
| `PARTS_AFTER` | propose | steps.py | the part list stop |
| `MIN_IOU` | 0.5 | steps.py | mean mask IoU below which the agent is skipped |
| `AGENTS` | astra, opus, fable, none | steps.py | job.json `agent` |
| `KEYED` | agent, estimate | steps.py | stages that take the key |
| `NO_KEY_SKIPPED` | estimate, mjcf, usd, urdf | steps.py | skipped without an agent |
| `NO_KEY_SKIP` | turned off: the friction needs the job's model and API key | steps.py | their skip note |
| `ADDED` | propose, parts | steps.py | records that read as pending when missing |
| `PROVIDER` | astra OpenAI, opus and fable Anthropic | steps.py | key provider |
| `KEY_VAR` | `OPENAI_API_KEY` for astra, `ANTHROPIC_API_KEY` for opus and fable | steps.py | key file line |
| `PARTS_MODES` | vlm, vlm_edit, user | steps.py | who lists the parts |
| `EFFORTS` | low, medium, high, xhigh, max | steps.py | effort levels |
| `GEOMETRY_MODES` | off, inspect, sculpt (default inspect) | steps.py | LiDAR geometry modes |
| `UNDISTORT_VERSION` | 1 | steps.py | version of frames/undistort.json |
| `POLL_S` | 0.5 s | run.py | watch interval |
| exit codes | DONE 0, FAILED 1, BAD 2, WAITS 3, 128 + signal | run.py | command results |
| `ALWAYS` | runs, key_file | run.py | flags that every next command repeats |
| `LATE_SETTINGS` | calibration, parts, view0 | run.py | settings that a started build still takes |
| `KEY_FILES` | astra openai.env, opus and fable anthropic.env | run.py | default key files |
| `FRAMES` | 240 | turntable.py | frames of the 360 video |
| `FPS` | 30 | turntable.py | frames per second (8 s video) |
| `SIDE` | 720 px | turntable.py | square frame side |
| `SAMPLES` | 32 | turntable.py | Cycles samples per pixel |
| `ELEVATION_DEG` | 20° | turntable.py | camera angle above the horizontal |
| `CRF` | 23 | turntable.py | H.264 quality (preview uses 28) |
| keyframe interval | 60 frames (2 s) | turntable.py | `g` of the encoder |
| `RENDER_TIMEOUT_S` | 1200 s | turntable.py | Blender time limit |
| render progress | every 2 s, at most 0.9 | turntable.py `_count` | PROGRESS while Blender renders |
| `UPRIGHT_TO_W` | rows (1,0,0,0), (0,0,−1,0), (0,1,0,0), (0,0,0,1) | turntable.py | frame S into the script's W |
| script defaults | 180 frames, 30 fps, 640 px, 32 samples, elevation 0 | blender/turntable.py | used without arguments |
| field of view | 30° | blender/turntable.py | horizontal and vertical |
| camera distance | `1.3 r / tan(15°)` | blender/turntable.py | r is half the box diagonal |
| world and light | gray 0.82, sun energy 3.0 | blender/turntable.py | render setup |

## Commands

| Command | Runs in | What it does |
|---|---|---|
| `python -m harpor.webapp [--runs DIR] [--host H] [--port P] [--demos DIR]` | `envs/web`, GPU machine | starts the web app server |
| `python -m harpor.webapp.run INPUT [--prompt NOUN] [settings]` | `envs/web` | runs a whole job in the terminal |
| `python -m harpor.webapp.run --resume ID [answers]` | `envs/web` | takes the next step of a job |
| `python -m harpor.webapp.jobs package --job J` | `envs/web` (`package` stage) | writes `results.zip` |
| `python -m harpor.webapp.turntable render --job J --sif SIF` | `envs/sam3d` | renders the 360 video frames in Blender (`--blender CMD` in tests) |
| `python -m harpor.webapp.turntable encode --job J` | `envs/web` | encodes `turntable.mp4` |
| `blender -b --factory-startup --python-exit-code 1 --python turntable.py -- ARGS.json` | Blender in the sandbox | renders one turn of one GLB |
| `python -m harpor.webapp.video topics --job J` | `envs/web` | `topics` stage |
| `python -m harpor.webapp.video analyze --job J` | `envs/web` | `frames` stage |
| `python -m harpor.webapp.video extract --job J` | `envs/web` | `extract` stage |
| `python -m harpor.stage_a.sam3_masks --scene J/scene --prompt=NOUN [--pick NAME=K]` | `envs/sam3seg` | `masks` stage |
| `python -m harpor.stage_a.mvsam3d prep` (also `da3`, `sam3d`, `place`) | `envs/sam3d`, `da3` in `envs/da3` | Stage A stages |
| `python -m harpor.webapp.lidar scale --job J` | `envs/web` | `lidar` stage |
| `python -m harpor.webapp.views select --job J` | `envs/web` | `select` stage |
| `python $C/harpor/physics/vomp_run.py --glb J/run/canonical.glb --out J/run/vomp --opaque-input` | `envs/vomp11`, from `$G/VoMP` | `vomp` stage |
| `python -m harpor.parts.stage propose --job J [--key-file F --agent A --effort E]` | `envs/sam3d` | `propose` stage |
| `python -m harpor.stage_a.part_masks --run J/run --proposal J/run/proposal.json --out J/run/parts/sam3` | `envs/sam3seg` | first step of `parts` |
| `python -m harpor.parts.stage vote` (or `whole`), then `split --sif SIF`, then `finish` | `envs/sam3d` | the rest of `parts` |
| `python -m harpor.webapp.agent_step --job J --sif SIF --key-file F --agent A --lidar-geometry M` | `envs/sam3d` | `agent` stage |
| `python -m harpor.webapp.physics_auto align --job J` | `envs/sam3d` | `align` stage |
| `python -m harpor.webapp.estimate_step --job J --key-file F --agent A` | `envs/sam3d` | `estimate` stage |
| `python -m harpor.physics.mjcf` (also `usd`, `urdf`) `--glb ... --summary ... --name NAME --out ...` | `envs/mujoco` | the physics model stages |
| `python tests/fake_steps.py STAGE --job J [--key-file F] [--agent A]` | tests | stand-in of one stage |
| `python tests/fake_launch.py MODULE [ARGS]` | tests | runs the server or `run.py` with the stand-ins |
| `bash harpor/webapp/start_slurm.sh JOBID [PORT]` | login node | starts or reuses the server inside a Slurm job |
| `bash harpor/webapp/open_slurm.sh JOBID [LOCAL_PORT]` | laptop | runs start_slurm.sh over SSH, forwards the port, opens the login URL |

## Terms

| Term | Meaning |
|---|---|
| job folder (J) | `RUNS/<job_id>/`, the folder of one job |
| runs folder (RUNS) | the folder of all job folders, `$G/webapp_runs` by default |
| job id | `YYYYmmdd-HHMMSS-<6 hex>` |
| Runner | the object in the server process that runs every stage of every job of one runs folder |
| holder | the server or `run.py` process that `RUNS/.runner.json` names |
| analysis | the `topics` and `frames` stages, run at once in a thread of their own |
| build | the stages from `extract` to `package`, run one job at a time by the worker thread |
| busy | a job in analyzing, queued or running |
| stage record | `{status, started, ended, returncode, note}` of one stage in job.json |
| done marker | the file whose presence (or content) makes `steps.done` true |
| guard | a reason that fails a stage even after exit code 0 (`steps.guard`) |
| skip reason | the note of a skipped stage (`steps.skip`) |
| keyed stage | a stage that takes the API key: `agent`, `estimate`, and `propose` in a VLM parts mode |
| optional stage | a stage whose failure only warns: `turntable` |
| review | the status of a job that waits for the user |
| `NO_KEY` | the warning of a job that reached a keyed stage without a key |
| `key_ok` | job.json flag: the Runner holds a key for the job's agent |
| stale scale | a LiDAR scale whose calibration or estimator version no longer matches |
| token gate | the middleware that needs the login cookie on every request |
| allowlist | `server.ALLOW`, the paths that the file route serves |
| `key_found_in` | the session files that the agent result says hold the key |
| cursor | the (stage, byte offset, start time) of the event stream |
| 360 video | the `turntable` stage output, one loop of the object turning |
| stand-in stages | `tests/fake_steps.py`, the GPU-free stages of the tests |

## README and code differences

- README.md:1074-1080 lists the stages without `propose` and `parts`. Code steps.py:67-68 puts both between `place` and `agent`.
- README.md:1080-1081 lists the GPU stages without `parts`. Code steps.py:69 includes `parts`.
- README.md:1081 and README.md:1445 say that the agent and estimate stages take the key. Code steps.py:210-215 also gives the key to `propose` of an articulated job in a VLM parts mode.
- README.md:1085-1089 lists the routes without `GET` and `POST /api/jobs/{id}/parts`. Code server.py:888-920 has both.
- README.md:1089-1091 lists the start body without `effort`, `articulated`, `parts_mode`, `parts`, `split`, `lidar_geometry` and `undistort`. Code server.py:675-747 takes all of them.
- README.md:1093-1097 lists the terminal settings without `--undistort`, `--lidar-geometry`, `--effort`, `--articulated`, `--parts`, `--edit-parts` and `--no-split`. Code run.py:609-646 has them.
- README.md:1468-1472 lists the content of results.zip without `parts.glb`, `parts.json` and `proposal.json`. Code jobs.py:1091-1093 packs them for an articulated job.
- README.md:1073 says that the app takes one rigid object. The code also builds articulated objects (steps.py:153-156, jobs.py:209-239).
- README.md:1224-1226 says that job folders of older versions are not supported. Code steps.py:127-134 still reads a job without `propose` and `parts` records (made from commit f6e72c4 to 2026-11-25), with both as pending.
- README.md:1445 puts the key file under `/dev/shm`. Code jobs.py:460-462 uses the system temporary folder where `/dev/shm` is missing, as on macOS.
- README.md:1134 gives 20 GB and 2 GB. Code server.py:171 and server.py:570 use binary units (20 << 30 and 2 << 30 bytes), and the messages say GB.
- The server.py docstring (server.py:71-73) says that a run after a calibration change stops in review. Code jobs.py:757-760 stops only when the job was in review or `auto_continue` is off (test test_a_done_job_says_when_its_scale_is_stale runs through).

## Open questions

- run.py:555 builds a `lidar_geometry` change for `POST /continue` on a started build, but run.py:542-545 refuses `--lidar-geometry` first, because it is in `SETTINGS` and not in `LATE_SETTINGS`. That path looks unreachable. It is unclear whether a terminal change of the LiDAR geometry mode on a started build is meant to work.
- All servers of one user on one machine share `/dev/shm/harpor-webapp-<uid>`, and each Runner deletes every `*.env` there at start and at shutdown (jobs.py:531-532, 816-817). A second server on another runs folder can delete a key file while a keyed stage of the first runs. Whether the stage still reads the file after its start depends on `agent_step` and the controller, which this chapter does not cover.
- The thumbnail route (server.py:651-656) follows a symbolic link with `is_file()`, while the file route refuses links that leave the job folder. The frames stage writes the thumbnails, so the effect is unclear.
- `TokenGate` passes every scope that is not HTTP to the app without the cookie (server.py:1035-1036). The app has no websocket route, and no test covers a websocket scope.
- No code writes job.json `ignore_low_iou`. README.md:1199 names it, so a person must add it by hand.
- README.md:1223 says that the upright turn, the render time and the file size of the 360 video are not yet verified on ICE.
