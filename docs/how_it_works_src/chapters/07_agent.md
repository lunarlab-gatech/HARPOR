# Stage B: the agent session

Stage B gives the mesh of Stage A to an agent. The agent is a language model that works with tools in a sandbox. The agent edits a copy of the mesh and calls helper commands that run on the host. The host keeps the clock, the record of every helper call, the checks of each result and the choice of the deliverable. This chapter follows the stage from its command line to the records that it leaves in the job folder J. A path that starts with S is relative to the agent session folder `J/agent/s`.

## Purpose and place in the pipeline

The `agent` stage has two modes. A **refinement** repairs the geometry, texture and materials of the posed Stage A mesh against the photos. An **articulation** gives each moving part of a split object a joint. An articulation can also cut out parts that the split missed and move faces between parts. An articulated job whose `parts` stage wrote `J/run/parts.glb` gets an articulation, and every other job gets a refinement.

The input and the output are binary files of the GL Transmission Format (glTF), called GLB files. A refinement starts from `J/run/posed.glb`, the placed mesh of Stage A (see the chapter "Stage A: masks, views, depth, MV-SAM3D and placement"). An articulation starts from `J/run/parts.glb` and `J/run/parts.json` of the `parts` stage (see the chapter "Articulated objects"). The `align` stage uses the stage's GLB in place of the Stage A mesh (see the chapter "Physical properties and simulation models").

The stage runs on the host in the `envs/sam3d` environment, from the repository root. The Codex command-line interface (CLI) runs inside a container that holds the API key. The Claude loop runs on the host with the key in its memory. The Claude loop runs the model's shell commands in a second container without the key and without network. The helper commands run on the host, and their Blender runs in a third container.

### When a job skips the stage

`steps.skip` skips the stage in two cases. The first case is a job whose agent is `none`. The second case is a poor placement: the mean mask intersection over union (IoU) in `J/run/placement.json` is below 0.5 (`steps.MIN_IOU`). The value comes from the key `check.mean_mask_iou`. A job with `ignore_low_iou` set to true in `job.json` runs the agent anyway, so that the agent can repair a poor mesh.

| Case | Note of the skipped stage |
|---|---|
| no agent, rigid job | `turned off: physics uses the Stage A mesh` |
| no agent, articulated job | `turned off: without the agent the parts get no joints, and the job makes no physics files` |
| mean mask IoU under 0.5 | `Stage A mean mask IoU X is below 0.5`, then which mesh physics uses |

The physics stages then use `run/posed.glb`, or `run/parts.glb` without joints for an articulated job.

### How the deliverable reaches physics

`steps.next_glb` picks the GLB for the stages after the agent. `next_glb` first asks `steps.agent_glb` for the agent's deliverable. `agent_glb` reads `J/agent/result.json` and accepts the file under `glb` only when these conditions hold:

- `source` is set, and `verdict` is not `fallback_original`.
- The file is a regular file under `J/agent/s`, not a symbolic link, and its resolved path stays inside `J/agent/s`.
- The path is not in `key_found_in`, the list of files that hold the API key.

Without such a file, `next_glb` takes `J/run/parts.glb` for an articulated job that has one, and else `J/run/posed.glb`. A deliverable with the verdict `needs_review` counts as the agent's deliverable.

## Source files

| File | Role |
|---|---|
| `harpor/webapp/agent_step.py` | the entry point of the stage |
| `harpor/agent/controller.py` | session folder, containers, watchdog, rounds, GLB checks, choice of the deliverable, `result.json` |
| `harpor/agent/server.py` | the tool server on a Unix socket |
| `harpor/agent/claude_agent.py` | the Claude loop over the Messages API |
| `harpor/agent/docker_guard.py` | removes a docker container after its `docker run` ends |
| `harpor/agent/evidence.py` | writes `S/control/evidence.json` |
| `harpor/agent/prompts/` | four prompt files and the code that joins them |
| `harpor/agent/claude/SYSTEM.md` | the system prompt of the Claude agent |
| `harpor/agent/codex/AGENTS.md` | the manual of the Codex agent |
| `harpor/agent/codex/config.toml` | the settings of the Codex CLI |
| `harpor/agent/fake_agent.py` | the tests' stand-in for the agent, Blender and the simulator |
| `containers/harpor-agent.def` | the Apptainer image of the sandbox |

The chapter "Installation, environments and deployment" describes the build of the image.

## Starting the stage

### The command line

The job runner builds the command in `steps.command` (see the chapter "The web app server, the job runner and the command line"):

```
python -m harpor.webapp.agent_step --job J --sif SANDBOX --key-file F \
    [--agent astra|opus|fable] [--lidar-geometry off|inspect|sculpt] [--effort E]
```

The runner always passes `--sif`, `--key-file`, `--agent` and `--lidar-geometry`. The runner adds `--effort` only when `job.json` sets an effort. For an articulated job, the runner also exports `HARPOR_MUJOCO=$G/envs/mujoco/bin/python`. The runner writes the key file to `/dev/shm/harpor-webapp-<uid>/<job_id>.env` for this stage only and deletes the file when the stage ends.

The sandbox is an Apptainer image, a Singularity Image Format (SIF) file, or a docker image named `docker:IMAGE`. The flag `--lidar-geometry` sets how the session uses measured Light Detection and Ranging (LiDAR) returns.

| Flag | Default | Meaning |
|---|---|---|
| `--job` | required | the job folder J |
| `--sif` | required | the sandbox: a SIF path, or `docker:IMAGE` |
| `--key-file` | required | env file with `OPENAI_API_KEY=` (astra) or `ANTHROPIC_API_KEY=` (opus, fable) |
| `--agent` | `astra` | `astra`, `opus` or `fable` |
| `--lidar-geometry` | `job.json` `lidar_geometry`, else `inspect` | `off`, `inspect` or `sculpt` |
| `--effort` | `EFFORT` of the agent | `low`, `medium`, `high`, `xhigh` or `max` |

`main` refuses an effort other than `xhigh` for `astra` with the message `astra's Codex session runs at xhigh; leave --effort out or give xhigh`. Then `main` installs `tools._on_sigterm` as the handler of SIGTERM and calls `run`.

### Agents, models, efforts and budgets

`agent_step` maps each web app agent to one of the controller's two agents (`AGENTS`), and to a model and an effort (`MODEL`, `EFFORT`).

| `--agent` | Controller agent | Model | Default effort | Build budget |
|---|---|---|---|---|
| `astra` | `codex` | `gpt-6.2-astra` | `xhigh`, fixed | 900 s, or 1,500 s for an articulation |
| `opus` | `claude` | `claude-opus-5-5` | `xhigh` | the same |
| `fable` | `claude` | `claude-fable-5-2` | `high` | the same |

The effort is the reasoning effort of the model. Opus runs at `xhigh`, the effort of the GPT-6-Astra comparison runs. Fable runs at `high`, which Anthropic advises for Fable 5.2. The reason is that Fable's `xhigh` turns run longer and use many more tokens for uneven gains. The flag `--effort` replaces the default of a Claude agent, and a Codex session always runs at `xhigh`.

A refinement's build round has 900 s (`agent_step.BUDGET_S`, equal to `controller.BUDGET_S`). The paper's 600 s ran out in every GPT-6.2-Astra build of 2026-11-21. An articulation's build round has 1,500 s (`ARTICULATED_BUDGET_S`). Both office chair runs of 2026-11-10 and 2026-11-11 needed more than 900 s, with 1,031 and 1,152 counted seconds. The owner chose 1,500 s on 2026-11-25. Repair and planning rounds have budgets of their own (see "Rounds" below).

### The steps of run

`run(job_dir, sif, key_file, agent, lidar_mode, effort)` takes these steps:

1. `run` refuses an unknown agent with `--agent is astra, opus, fable, not '...'`.
2. `run` refuses a missing key file with `no key file F`.
3. `run` reads every key of the key file (`controller.read_keys`), not only the key of this agent. The keys serve the scrub of the outputs.
4. `run` deletes `J/agent/s` when the folder exists, because `prepare_session` needs a fresh folder. Such a folder comes from an earlier try that failed or was cancelled.
5. `run` deletes `J/agent/result.json` and `J/agent/evidence.json`.
6. `run` chooses the mode. An articulated job (`job.json` `articulated` true) with `J/run/parts.glb` gets `articulation`, and every other job gets `refinement`.
7. In an articulation, `run` takes `J/run/parts.glb` as the original, `J/run/parts.json` as the part list and 1,500 s as the build budget. A missing `parts.json` stops the stage with `no ...; the parts stage did not finish`.
8. In an articulation, `check_mujoco` splits `HARPOR_MUJOCO` like a shell line and requires that its first word names an existing program. Otherwise the stage stops with a message that points to `setup/mujoco.sh`. That program is the python of `envs/mujoco`, which runs Multi-Joint dynamics with Contact (MuJoCo). Without it, every articulation round would end as `sim_unavailable`.
9. In a refinement, `run` takes `J/run/posed.glb` as the original and 900 s as the build budget.
10. `run` reads the views with `mvsam3d.session_views`: every camera of `J/run/cameras.json`, with `K`, `w2c`, `width`, `height`, `image` and `mask`.
11. `run` picks the LiDAR geometry mode: the flag, else `job.json` `lidar_geometry`, else `lidar_geometry.DEFAULT_MODE` (`inspect`). An unknown mode stops the stage.
12. `run` builds the LiDAR request with `geometry_request` (below).
13. `run` sets the effort: none for `astra`, else the flag or the agent's `EFFORT`.
14. `run` calls `controller.prepare_session` with `rounds=True` and `metric=True`. The call also passes the mode, the original, the part list, the views and the source line. It passes the agent, the model, the effort, the LiDAR request and the build budget too.
15. In an articulation, `run` calls `physics_review.prepare`, which sets up the judge. The judge runs at the session's effort, or at `xhigh` for `astra`.
16. `run` prints the session line and calls `controller.run_container_session(root, sif, key_file, budget_s=budget)`.
17. In a `finally` block, `run` publishes the evidence (below).
18. `run` reads `S/result.json`, scrubs it, replaces every number that is not finite with null and writes `J/agent/result.json`.
19. `run` prints the summary of the result.

### The LiDAR geometry request

`geometry_request(J, job, requested)` returns `{requested, index, reason}`. The request `off` returns no index and no reason. For `inspect` and `sculpt`, the function tests these conditions in order and stops at the first one that fails:

| Condition | Reason when it fails |
|---|---|
| LiDAR is on for the job | `LiDAR is off for this job` |
| the LiDAR scale record is current (`steps.done("lidar", J)`) | the record is missing, failed or stale |
| `J/pool/lidar.json` holds `geometry.sha256` | the LiDAR stage kept no measured returns |
| the metric scale agrees in four records | the scale differs, so selection must run again |
| `J/lidar/geometry/index.json` has the recorded sha256 | the returns changed after the scale record |
| `J/run/lidar/geometry/index.json` has that sha256 as `pool_index_sha256` | the run's returns are not those of the LiDAR stage |
| each mask `J/run/masks/N.png` has the pool's `mask_sha256` | a view's mask changed after the LiDAR stage |

The four records of the scale are `J/pool/lidar.json` (`s`), `J/selection.json` (`metric_scale.s`), `J/run/prep.json` (`metric_scale`) and `J/run/placement.json` (`metric_scale`). Two values agree when they differ by at most 1e-9 times the larger of 1 and the LiDAR record's value. When every condition holds, `index` is the path of `J/run/lidar/geometry/index.json`. `prepare_session` passes the request to `lidar_geometry.freeze`, which returns the effective mode: `off`, `unavailable`, `inspect` or `sculpt`. The chapter "Host checks, the judge and LiDAR geometry" describes the frozen evidence.

### The source line of the manifest

The manifest's `source` key describes how the original was made. `agent_step.source` writes, for example:

```
MV-SAM3D from 8 frames from a video of the chair, with Depth Anything 3 cameras;
pose (scale, shift, small rotation) fitted to the 8 SAM 3 masks
```

The input kind is "a video", "a rosbag" or "a Stray Scanner capture" (`jobs.INPUTS`). A job with a part list adds a clause that names `input/parts.json`. That clause says that part masks split the mesh into parts. For a job that skips the split, the clause says that the mesh is one part object. The agent then cuts the parts out of that object.

### What the stage writes to J/agent

| Path | Content |
|---|---|
| `J/agent/s/` | the session folder S |
| `J/agent/result.json` | `S/result.json` without the keys, with null for each number that is not finite |
| `J/agent/evidence.json` | `S/control/evidence.json`, treated the same way |

`scrub` replaces each key of the key file with `[redacted API key]` in every string, dictionary keys included. The Codex agent can read its key from `/proc`, so its finish text or its commands can hold the key. `finite` replaces not-a-number (NaN) values and Infinity with null, because the browser's `JSON.parse` refuses them. `publish_evidence` runs in a `finally` block. So `J/agent/evidence.json` also exists after a failure or a cancel, once the controller wrote evidence for one round. A session without rounds has no evidence file, and then the stage writes none.

### What the stage prints

The standard output of the stage is the stage's log, which the web app serves. The stage prints these lines:

- Before the session: `session: MODE, build budget B s; LiDAR geometry: requested R, effective E`, with the reason when the geometry is unavailable.
- After the session: the source, the verdict, the exit, the name of the exit code, the wall time and the GLB path.
- The model and the effort. A Claude agent adds the turns, the tokens and the estimated cost.
- For an articulation: the joints delivered, the `set_joint` changes, the parts added, the face moves, the articulation reviews and the simulations.
- One line per round, with its kind, outcome, scope, stored candidate and finding codes. An articulation adds the requirement counts, the reduced ranges and the judge's verdict. The last line names the delivered candidate and the reason that it won.
- The reason, each limitation, and each rejected GLB with the reason for the rejection.
- The network commands, and a warning that names the files that hold the API key.

The reason, the limitations and the reasons of rejected GLBs go through `tools.printable`, which keeps one line of printable characters. The stage scrubs the keys again after that cleaning, because a key split by a dropped control character is whole only then.

### Cancel

The Cancel button of the web app sends SIGTERM to the stage's process group. `tools._on_sigterm` kills the Blender and MuJoCo processes that the stage started and raises `SystemExit(143)`. The controller's cleanup then kills the agent's process group and stops the tool server. The agent runs in a session of its own, so the signal to the stage's group does not reach the agent directly.

The stage exits with 143 and writes no `J/agent/result.json`, and the job's status becomes `cancelled`. Outside a cancel, a stage that exits with a code other than 0, or without `J/agent/result.json`, fails. The job then stops with the error `agent: ...`.

## The session folder

`controller.prepare_session` writes the **session folder** S, and every later step works in it. The folder has four parts: the host's copy of the original, the host-only `control/` folder, the agent's `work/` folder and the `session/` folder.

### Layout

```
S/  (J/agent/s)
  original.glb          the controller's copy of the input GLB
  result.json           the result record
  control/              host only
    agent.json  manifest.json  budget.json  events.jsonl  rounds.json  parts.json
    candidate.log  previews.log  evidence.json  ranges.json  hulls/
    exports/  staging/  candidates/vNN/  validate/  lidar/  physics/  physics_checks/
  work/                 the agent's /work
    AGENTS.md  candidate.blend  run_budget.json  finish.json  joints.json  plan.md
    input/      manifest.json  images/  masks/  parts.json  physics.json  lidar/
    original/   original.glb  previews/
    exports/  reviews/  checkpoints/  evidence/
    reviews_articulation/  set_joint/  simulate/  add_part/  move_faces/  sculpt/
  session/              logs and prompts
    prompt.txt  stderr.log
    codex.jsonl  last_message.txt  codex_home/config.toml     (Codex)
    claude.jsonl  claude_stdout.log  system.md                (Claude)
    rounds/NN/          the logs and the prompt of each earlier round
```

### Files of the session folder

| Path | Writer | Content |
|---|---|---|
| `S/original.glb` | `prepare_session` | the controller's copy of `posed.glb` or `parts.glb`, which no agent container sees |
| `S/result.json` | `run_session` | the result record |
| `S/control/agent.json` | `prepare_session` | `agent`, `model` and `effort` |
| `S/control/manifest.json` | `prepare_session` | the host's copy of the input manifest |
| `S/control/parts.json` | `prepare_session` | the host's copy of the part list, which the host's checks read |
| `S/control/rounds.json` | `prepare_session` | `{"max_builds": 3}`, whose presence turns the rounds on |
| `S/control/events.jsonl` | the helpers, `run_round` | one JSON object per line: what the helpers did |
| `S/control/budget.json` | `run_agent` | `started_at` and `budget_s` of the round |
| `S/control/candidate.log` | `build_candidate` | the Blender log of `candidate.blend` |
| `S/control/previews.log` | `make_previews` | the Blender log of the previews, and LiDAR baseline errors |
| `S/control/exports/` | `export_glb` | the host's copy of each export and its report |
| `S/control/staging/` | the helper Blender | where Blender writes each export first |
| `S/control/candidates/vNN/` | `store_candidate` | `candidate.glb`, read-only, and `report.json` |
| `S/control/evidence.json` | `evidence.write` | the evidence of a session in rounds |
| `S/work/AGENTS.md` | `prepare_session`, `start_round` | the Codex manual |
| `S/work/input/manifest.json` | `prepare_session` | the input manifest |
| `S/work/input/images/NNN.ext` | `prepare_session` | the photo of view NNN |
| `S/work/input/masks/NNN.ext` | `prepare_session` | the mask of view NNN |
| `S/work/input/parts.json` | `prepare_session` | the part list (articulation) |
| `S/work/input/physics.json` | `physics_review.prepare` | VoMP's properties on the input mesh (articulation) |
| `S/work/input/lidar/` | `lidar_geometry.freeze` | the fitting returns and a small manifest |
| `S/work/original/original.glb` | `prepare_session` | the agent's copy of the original |
| `S/work/original/previews/` | `make_previews` | renders of the original and `sheet.png` |
| `S/work/candidate.blend` | `build_candidate`, the agent | the scene that the helpers export |
| `S/work/run_budget.json` | the helpers, `run_agent` | the agent's view of the deadline |
| `S/work/finish.json` | `finish` | the agent's copy of the hand-off, which the controller never trusts |
| `S/work/evidence/round_NN.json` | `check_round` | the host's check of round NN |
| `S/work/plan.md` | the agent | the plan of a planning round |
| `S/session/prompt.txt` | `prepare_session`, `start_round` | the prompt of the round |
| `S/session/stderr.log` | `run_agent` | the agent's standard error |
| `S/session/codex.jsonl` | Codex | the event log of `codex exec --json` |
| `S/session/last_message.txt` | Codex | the agent's last message |
| `S/session/codex_home/config.toml` | `prepare_session`, `start_round` | the Codex settings |
| `S/session/claude.jsonl` | `claude_agent` | the Claude log |
| `S/session/claude_stdout.log` | `claude_agent` | the Claude trace |
| `S/session/system.md` | `prepare_session` | a copy of the Claude system prompt, for the record |
| `S/session/rounds/NN/` | `start_round` | the logs and the prompt of round NN |

The chapter "Host checks, the judge and LiDAR geometry" describes `S/control/validate/`, `ranges.json`, `hulls/`, `lidar/`, `physics/` and `physics_checks/`. The chapter "The agent's helper commands and Blender scripts" describes the folders that the helpers write in `S/work`.

### Who sees what

| Path on the host | Codex container | Claude shell | Helper Blender |
|---|---|---|---|
| `S/work` | `/work`, read-write | `/work`, read-write | its host path and `/work`, read-write |
| `S/session` | `/session`, read-write | not mounted | not mounted |
| `S/control/staging` | not mounted | not mounted | its host path, read-write |
| `S/control/exports` | not mounted | not mounted | its host path, read-only |
| the rest of `S/control`, `S/original.glb` | not mounted | not mounted | not mounted |
| `harpor/agent/bin` | `/opt/harpor-agent/bin`, read-only | the same | not mounted |
| the socket folder | `/opt/harpor-agent/sock`, read-only | the same | not mounted |
| `harpor/agent/blender` | not mounted | not mounted | its host path, read-only |
| `/etc/resolv.conf`, `/etc/hosts` | read-only | not mounted | not mounted |

No agent container sees `S/control` or `S/original.glb`. The deadline and the deliverable come from the events in `S/control/events.jsonl`, so the agent cannot forge them. The Claude shell does not see `S/session`, because `claude.jsonl` there is the source of the cost and the tool calls in `result.json`. The Codex container can write `S/session`. The controller therefore reads the logs there without following links, and it gets nothing from first-in first-out (FIFO) pipes and devices (`tools.read_jsonl`).

Every Blender run writes through any link that the agent puts in `work/`. So `exports/` is read-only for Blender, and no run can change the host's copies.

### prepare_session

```
prepare_session(root, prompt, views, *, source, metric, original=None, agent="codex",
                effort=None, model=None, rounds=False, lidar=None, mode="refinement",
                parts=None, budget_s=None)
```

`prepare_session` takes these steps:

1. The function refuses a mode other than `refinement` or `articulation`. It refuses a part list without the articulation mode, and the articulation mode without a part list.
2. The function builds the agent record with `agent_record`, which refuses settings that the agent does not take. These three refusals raise `ValueError` before any folder exists.
3. When `prompt` is None, the function loads the mode's prompt with `prompts.load`. In an articulation, the build budget goes into the prompt's budget sentence.
4. The function creates `work/input`, `work/exports`, `work/reviews` and `work/checkpoints`, and `control/exports` and `control/staging`. The two folders in `control` must exist, because the helper Blender container binds them.
5. The function creates an empty `control/events.jsonl` and writes `control/agent.json`. With `rounds=True`, it writes `control/rounds.json` as `{"max_builds": 3}`.
6. For Codex, the function writes `session/codex_home/config.toml` from `codex/config.toml` and copies `codex/AGENTS.md` to `work/AGENTS.md`. For Claude, it copies `claude/SYSTEM.md` to `session/system.md` as the record.
7. For each view i, the function copies the photo and the mask to `work/input/images/NNN.ext` and `work/input/masks/NNN.ext`. NNN is i with three digits, and ext is the source file's suffix. A view without its `image` or `mask` raises `KeyError` and stops the session. Both manuals tell the agent that every view has both files.
8. The function writes the manifest to `work/input/manifest.json` and `control/manifest.json`. In an articulation, it copies the part list to `work/input/parts.json` and `control/parts.json`.
9. The function copies the original to `S/original.glb` and `work/original/original.glb`, and it creates `work/original/previews/`.
10. With a LiDAR request, the function calls `lidar_geometry.freeze`. `freeze` writes `control/lidar` and `work/input/lidar` and returns the effective mode.
11. The function appends the LiDAR part of the effective mode (`prompts.lidar_text`), and with rounds the text `prompts.GUIDANCE`. It writes the result to `session/prompt.txt` in UTF-8.

### The input manifest

| Key | Content |
|---|---|
| `mode` | `refinement` or `articulation` |
| `frame` | `W, the OpenCV frame of input view 0: x right, y down, z forward` |
| `glb_axes` | the glTF axes, and the mapping (x, y, z)_W = (x, −z, y)_glTF that Blender's importer applies |
| `w_from_gltf` | the 3×3 matrix `frames.W_FROM_GLTF` |
| `cameras` | `K` and the OpenCV world-to-camera matrix `w2c` (4×4, column vectors), with pixel centers at integer coordinates |
| `source` | the source line |
| `units` | `meters`, or `relative: one unknown scale shared by all views` |
| `views` | one entry per view: `index`, `K`, `w2c`, `width`, `height`, `image`, `mask` |
| `parts` | `input/parts.json`, in an articulation only |

The web app always passes `metric=True`, so `units` is `meters`. The chapter "Coordinate frames and shared helpers" defines frame W.

### The two modes

| Item | Refinement | Articulation |
|---|---|---|
| original | `J/run/posed.glb` | `J/run/parts.glb`, one mesh node per found part |
| first prompt | `refinement_prompt.md` | `articulation_prompt.md`, with the build budget |
| extra inputs | none | `input/parts.json`, `input/physics.json` |
| helpers | `export_glb`, `review`, `checkpoint`, `finish` | these four, and `set_joint`, `add_part`, `move_faces`, `review_articulation`, `simulate` |
| verdicts | `complete`, `unchanged`, `needs_review` | `articulated`, `unchanged`, `needs_review` |
| verdicts that finish a round | `complete`, `unchanged` | `articulated` |
| host check | surface, and LiDAR with evidence | also joints, clearance, MuJoCo, requirements and the judge |
| planning round | never | once, after a structural finding |

`session_mode` reads the mode from `control/manifest.json`. A session folder from before the modes counts as a refinement.

## The sandbox

### One function for every container

`controller.container(sif, binds, cmd, env, env_file, pwd, network, dns, stdin)` returns the argument list that runs `cmd` in a sandbox container. The argument `sif` names a SIF file or `docker:IMAGE` (`docker_image`). The binds are `(source, target, read_only)` triples, and nothing else of the host is visible. `env_file` names a file of `KEY=VALUE` lines that become variables inside, which keeps the API key off the command line. `network=False` leaves only the loopback interface.

`dns=True` binds the Domain Name System (DNS) files `/etc/resolv.conf` and `/etc/hosts` read-only, under Apptainer only. `stdin=True` lets the command read the caller's standard input.

`_bind` refuses a source path that holds `:` or `,`, because Apptainer cannot bind such a path. The Blender runs of the `parts` stage's split and of the 360 video use the same function through `sif_blender`.

### Apptainer

Under Apptainer the argument list starts with `CONTAINER`:

```
apptainer exec --nv --containall --no-mount bind-paths
```

`--nv` gives the container the GPU, which Blender's Cycles renderer uses. `--containall` gives the container a clean environment and its own process ID (PID) namespace, as the code's comments state. `--no-mount bind-paths` turns off every bind path of the site's `apptainer.conf`. The ICE cluster's configuration binds `/scratch` and `/storage` into every container, and the flag keeps the rest of scratch out of the agent's reach. Without network, the list adds `--net --network none`. Then come one `--bind src:dst` per bind with `:ro` for a read-only bind, `--env-file`, one `--env K=V` per variable, `--pwd`, the SIF and the command.

### Docker

A sandbox named `docker:IMAGE` runs each container as a sibling docker container of IMAGE. The docker image of HARPOR names itself this way in `HARPOR_SANDBOX`. HARPOR then runs in its own container, which has the host's docker socket. The argument list is:

```
python docker_guard.py docker run --rm --init --entrypoint= --gpus all \
    --label harpor.sandbox=1 --user UID:GID [-i] [--network none] -v ... \
    -e HOME=/tmp -e TMPDIR=/tmp -e K=V ... [--env-file F] [-w PWD] IMAGE CMD
```

The container runs with the caller's user and group IDs, with every GPU and without the image's entrypoint. `HOME` and `TMPDIR` point to the container's own `/tmp`. Without network, the list adds `--network none`. Docker gives each container its own DNS configuration, so `dns` has no effect there.

The docker daemon reads bind paths on the host, so `_docker_source` maps each source path:

- Outside a container, where `HARPOR_HOST_DATA` is not set, every path stays as it is.
- A path in the repository is not bound, because the sibling runs the same image with the repository at the same path. In the image, `/opt/harpor-agent/bin` links to the repository's `harpor/agent/bin`.
- A path under `HARPOR_DATA` (default `/data`) maps to the same place under `HARPOR_HOST_DATA`.
- Any other path raises `ValueError`, because the host shares only the data folder.

The socket folder comes from `tempfile.mkdtemp`, and HARPOR's docker image puts `TMPDIR` in the data folder. So the sibling containers can see the socket.

### docker_guard.py

A killed `docker run` leaves its container running, because the container is a child of the docker daemon. The controller, the helpers, the Claude shell and the web app's Cancel all stop a sandbox by signalling or killing processes. `docker_guard.py` makes a docker container end when its `docker run` ends. The script takes `DOCKER run [options] IMAGE [command]` and refuses any other subcommand with a usage message.

1. The script names the container `harpor-` and 12 random hexadecimal characters.
2. The script opens a pipe and forks a child. The child calls `setsid`, so a signal to the caller's process group does not reach the child or its own children.
3. The child forks the guardian and exits, so the guardian is nobody's zombie.
4. The guardian points its standard streams to `/dev/null` and closes every other descriptor but the read end of the pipe. A caller that reads the sandbox's output to its end must see that end when `docker run` ends.
5. The script replaces itself with `DOCKER run --name NAME ...`, which keeps the write end of the pipe.
6. When `docker run` ends in any way, the guardian reads end of file and runs `DOCKER rm -f NAME` with a 120 s timeout. The command does nothing when `--rm` already removed the container.

The script imports nothing from HARPOR, because it runs from whatever folder the sandbox command runs in.

### The containers of a session

| Container | Builder | Command | Network | API key |
|---|---|---|---|---|
| Codex | `apptainer_command` | the key wrapper and `codex exec` | yes, with the DNS files | from `--env-file` |
| Claude shell | `shell_command` | `bash --noprofile --norc` | none | none |
| helper Blender | `blender_command` | `blender` | none under docker, no flag under Apptainer | none |

The Codex container binds `/work`, `/session`, the helper client, the socket folder and the DNS files. It sets `CODEX_HOME=/session/codex_home`, `HARPOR_TOOL_SOCKET=/opt/harpor-agent/sock/tools.sock` and `PREPEND_PATH=/opt/harpor-agent/bin`. Its working folder is `/work`, and its standard input carries the prompt. The Codex container is the only one that needs the network, so only it binds the DNS files. On ICE, users cannot set network rules, so nothing limits the Codex container's network. The README records a teddy session that fetched `get-pip.py` with `curl` and installed numpy, scipy and pillow.

The Claude shell has the binds of the Codex container without `/session` and the DNS files. It sets `HARPOR_TOOL_SOCKET` and `PREPEND_PATH`, gets no key file, works in `/work` and reads its commands from standard input.

The helper Blender container sees four things: the work folder at its host path and at `/work`, `control/staging`, `control/exports` read-only, and the Blender scripts read-only. The work folder is at its host path, so helper arguments need no mapping. The work folder is also at `/work`, so paths that the agent saved in the `.blend` still resolve. The tool server hands this command to the helpers as `HARPOR_BLENDER`.

### What the image holds

`containers/harpor-agent.def` builds the Apptainer image from Ubuntu 24.04. The image holds `ca-certificates`, `curl`, `xz-utils`, `git`, the system `python3` and the X and GL libraries that Blender needs. The image also holds Node.js 24.21.0 in `/opt/node`, the Codex CLI `@openai/codex@0.171.0` in `/opt/codex` and Blender 5.2.2 in `/opt/blender`. `PATH` starts with `/opt/codex/bin:/opt/node/bin:/opt/blender`. The image's test prints the versions of node, codex and Blender, and it fails when a library of Blender is missing. The docker image installs the same tools at the same versions.

### The user and the environment inside

Apptainer runs the container as the calling user, and docker runs it with `--user UID:GID`. Under Apptainer, `PREPEND_PATH` puts `/opt/harpor-agent/bin` first on `PATH`, so the agent calls the helpers by name. In a docker sandbox, `PREPEND_PATH` arrives as an ordinary variable. The helper client in that folder uses only the standard library, because it runs on the container's system `python3`. Blender 5.2 runs headless in the shell. Both manuals tell the agent to put `--python-exit-code 1` before `--python`, or a failing script still exits with 0.

## The three agents

### The agent record

`control/agent.json` holds `agent`, `model` and `effort`, and `agent_record` builds it with these rules:

- `codex` takes no effort other than `xhigh` and no model other than `gpt-6.2-astra`. Its record is `{"agent": "codex", "model": "gpt-6.2-astra", "effort": "xhigh"}`.
- `claude` takes an effort from `low`, `medium`, `high`, `xhigh` and `max`, with `xhigh` as the default (`CLAUDE_EFFORT`). It takes the model `claude-opus-5-5`, the default, or `claude-fable-5-2`.
- Any other agent name raises `ValueError`.

`run_container_session` reads the record and starts the agent that the record names.

### GPT-6.2-Astra through the Codex CLI

#### The command

```
sh -c 'export CODEX_API_KEY="$OPENAI_API_KEY"; unset OPENAI_API_KEY; exec "$@"' codex \
  codex exec --dangerously-bypass-approvals-and-sandbox --skip-git-repo-check \
    --strict-config -C /work -m gpt-6.2-astra -c 'model_reasoning_effort="xhigh"' \
    --json -o /session/last_message.txt -
```

`codex exec` reads its key only from `CODEX_API_KEY`. The key file holds `OPENAI_API_KEY`, so a shell in the container copies the value, removes the old variable and starts Codex. The controller never reads the key for this. The key stays in the container's environment. The settings keep the key out of shell commands, but the agent can still read it from `/proc`. So the controller searches the session folder for the key afterwards (`find_key`).

The flags turn off Codex's own sandbox and approvals inside HARPOR's container, with the settings that the paper ran GPT-6-Astra with. `--strict-config` refuses unknown settings, and `-C /work` sets the working folder. `--json` writes the event log to standard output, which the controller sends to `S/session/codex.jsonl`. `-o` writes the last message to `S/session/last_message.txt`. The final `-` makes Codex read the prompt from standard input, which is `S/session/prompt.txt`.

#### The settings

`prepare_session` copies `harpor/agent/codex/config.toml` to `S/session/codex_home/config.toml`, and `CODEX_HOME` points Codex to that folder.

| Setting | Value | Reason |
|---|---|---|
| `model` | `gpt-6.2-astra` | the agent's model |
| `model_reasoning_effort` | `xhigh` | the paper's extra-high effort |
| `approval_policy` | `never` | no approvals inside the container |
| `sandbox_mode` | `danger-full-access` | no Codex sandbox inside the container |
| `web_search` | `disabled` | the default turns live web search on without a sandbox |
| `shell_environment_policy.ignore_default_excludes` | `false` | the default passes variables such as `CODEX_API_KEY` to shell commands |
| `analytics.enabled` | `false` | no analytics |
| `feedback.enabled` | `false` | no feedback |

Every key passes `--strict-config` with Codex 0.171.0, which the owner tested on ICE on 2026-11-20. The defaults in the file's comments come from the Codex source at version 0.162.1.

#### The manual

`prepare_session` copies `harpor/agent/codex/AGENTS.md` into the work folder, and `start_round` writes the file again at each round. The manual describes the folder layout, headless Blender, the rounds, the syntax of every helper and the LiDAR tools. The paper's prompts name the helpers but not their arguments, so the manual adds the syntax. The manual also says that time in `export_glb` and `simulate` does not count, and that the deadline moves by up to 600 s.

#### Exit names

| Return code | `cli_exit` |
|---|---|
| 0 | `success` |
| 1 | `error_or_interrupted` |
| 130 | `cancelled` |
| 143 | `terminated` |

Codex exits with 1 on SIGINT, so a session that the controller stops after `finish` shows `error_or_interrupted`. A negative return code becomes `signal NAME`, and any other code becomes `exit N`.

### Claude Opus 5.5 and Claude Fable 5.2 through claude_agent.py

`harpor/agent/claude_agent.py` is HARPOR's own loop over Anthropic's Messages API. The loop uses the `anthropic` software development kit (SDK) 1.15.0, which `envs/sam3d` must hold. The loop runs on the host as the session's agent process, with the controller's interpreter. The loop runs under the same watchdog, tool server, deadline, checks and fallback as Codex.

#### The command

```
python -m harpor.agent.claude_agent ROOT --sif SANDBOX --sock-dir DIR --key-file FILE \
    --model claude-opus-5-5 --effort xhigh
```

`controller.claude_command` builds the command with absolute paths, because the loop runs from the repository and not from the work folder. A docker sandbox keeps its name `docker:IMAGE`. The loop's own command line takes these arguments:

| Argument | Default | Meaning |
|---|---|---|
| `ROOT` | required | the session folder |
| `--sif` | required unless `--shell host` | the sandbox of the shell |
| `--sock-dir` | required | the folder of the tool server's socket |
| `--key-file` | required | a file with the line `ANTHROPIC_API_KEY=...` |
| `--effort` | `high` | one of `low`, `medium`, `high`, `xhigh` and `max` |
| `--model` | `claude-opus-5-5` | `claude-opus-5-5` or `claude-fable-5-2` |
| `--shell` | `container` | `host` runs bash on the host in `ROOT/work`, for tests and local runs only |

The controller always passes `--model` and `--effort`, so the default `high` applies only to a run by hand. Opus 5.5's own default effort is `medium`, so the loop always sends the effort. The command line takes neither another system prompt nor another image size.

#### The key

`read_key` takes the value of the first `ANTHROPIC_API_KEY=` line, without one pair of quotes around it. A missing line or an unreadable file gives None. The key goes to the `anthropic` client and nowhere else. The log, the standard output and every text tool result pass through `redact`, which replaces the key with `[redacted]`. Without a key, the loop ends at once with the reason `no_key` and exit code 3.

#### The requests

`request_params` builds every part of a request except the messages, once per session. The system prompt and the tools then stay byte-stable, which keeps the cache and the thinking blocks valid.

| Parameter | Value |
|---|---|
| `model` | the session's model |
| `max_tokens` | 64,000 |
| `system` | the text of `claude/SYSTEM.md`, with one cache breakpoint of type `ephemeral` |
| `tools` | `bash`, `str_replace_based_edit_tool` and `view_image` |
| `thinking` | `{"type": "adaptive", "display": "summarized"}` |
| `output_config` | `{"effort": EFFORT}` |
| `cache_control` | `{"type": "ephemeral"}`, the automatic caching of the conversation |
| `betas` | `server-side-fallback-2026-07-01` |
| `fallbacks` | `default`, the server-side refusal fallback |

The first user message is `S/session/prompt.txt`, unchanged. The history is append-only: each response's content goes back unchanged as the assistant turn. The one exception is the API's rule for a fallback in the middle of the output. Both models take the same requests, so the model is the only difference. The client retries connection errors and the statuses 408, 409, 429 and 5xx up to 4 times (`MAX_RETRIES`).

#### The bash tool

The `bash` tool (type `bash_20250124`) keeps one persistent `bash --noprofile --norc` for the session, started at the first use. The shell runs in the container of `controller.shell_command`, or on the host with `--shell host`. The shell's standard error goes into its standard output.

`ContainerShell.run` sends each command as `eval -- 'COMMAND' < /dev/null`. A `printf` follows with an end marker, a random 16-character token and the exit status. The empty standard input stops a command that reads input from eating the text that follows. The marker's text is split by `%s`, so `set -x` echoing the line cannot fake the marker. A reader thread collects the output until the marker appears.

| Rule | Value |
|---|---|
| time per command | 300 s (`COMMAND_TIMEOUT_S`), then the shell restarts and the result is an error |
| output to the model | at most 30,000 characters: the first 2,000, a line with the count left out, then the end |
| output kept while a command runs | the first 8 KiB and the last 256 KiB, once the output passes 1 MiB |
| exit code | `[exit code N]` at the end when the code is not 0 |
| empty output | `(no output)` |
| a zero byte in the command | an error result |

The loop notices the shell's exit from end of file, or every 0.5 s (`POLL_S`) from the process itself. A job left in the background can hold the output open. The loop then takes what still arrives for 0.5 s (`DRAIN_S`) and stops. After an exit, the result ends with a note: the next command starts a new shell in `/work`, without the earlier folder changes and variables. The input `{"restart": true}` starts a new shell on request.

The shell stays in the agent's process group, so the controller's signals reach the shell. `kill_tree` stops the shell with every process that it started. The loop finds those processes by parent PID in `/proc`, or with `ps` on other systems. The host shell's environment drops `BASH_ENV`, `ENV` and every variable that starts with `ANTHROPIC_`, `OPENAI_` or `CODEX_`. `BASH_ENV` and `ENV` would make bash read a file even with `--norc`. Under Apptainer, `--containall` already gives the shell a clean environment.

#### The text editor

The text editor (type `text_editor_20250728`, named `str_replace_based_edit_tool`) runs on the host. It takes the commands `view`, `create`, `str_replace` and `insert`. A path is `/work/...`, the same file at its host path, or a path relative to `/work`. The editor refuses a path with `..` and a path that resolves outside `S/work`. `WorkFiles.open` then opens the file one component at a time with `O_NOFOLLOW`, so a symbolic link swapped in after the test cannot lead outside.

- `view` shows a file with line numbers, or a folder two levels deep without hidden files. `view_range` picks lines, with -1 for the end. The output stops at 30,000 characters (`max_characters`).
- `create` writes a whole file and makes its folders.
- `str_replace` replaces text that occurs exactly once, and it shows the edited lines with 3 lines of context.
- `insert` adds text after `insert_line`, where 0 is the top of the file.

The editor reads at most 64 MiB. The editor refuses binary files, which hold a zero byte or invalid UTF-8.

#### The view_image tool and the image budget

`view_image` is HARPOR's own tool. It shows a Portable Network Graphics (PNG) or Joint Photographic Experts Group (JPEG) file under `/work`. Its input must be exactly `{"path": ...}`. The loop validates the input itself, because eager input streaming skips the server's validation. The tool recognizes the format by the file's first bytes.

| Rule | Value |
|---|---|
| long side | at most 2,576 px (`MAX_IMAGE_SIDE`), the limit of both models, with Lanczos downscaling |
| PNG | sent lossless while its base64 fits 2,500,000 bytes, about 1.9 MB of file |
| re-encoding | a downscaled PNG stays PNG when it fits, and every other re-encoded image goes as JPEG at quality 92, else 80, else 70 |
| transparency | becomes white in a JPEG |
| largest image | 3,750,000 bytes, whose base64 stays under the API's 5 MB per image |
| session budget | 100 images and 24,000,000 bytes of base64 (`ImageBudget`) |

A file that needs no downscaling and fits goes as it is. Every image stays in the history and goes with every later request, which the API limits to 32 MB. An image over the session budget gets an error result. That result asks the model to use the numbers in the review files, or a smaller image. The text line of a result names the path, the original size and the size shown.

#### The turn loop

Each turn sends the whole history and streams the answer. The loop then logs the response, adds the response's cost and acts on its stop reason.

| Stop reason | Action | End reason and exit code |
|---|---|---|
| `refusal` | runs nothing of the turn | `refusal`, 2 |
| `pause_turn` | sends the content back and continues, at most 5 times in a row | `pause_turn_limit`, 3, at the sixth pause |
| `model_context_window_exceeded` | runs nothing, because the history cannot shrink | the same name, 0 |
| `tool_use` | runs every tool call in order | none, the loop continues |
| any other, without tool calls | stops | the stop reason, 0 |
| any other, with tool calls | answers each call with a not-run error | none, the loop continues |

A refusal can cut a tool call off in the middle of its input, so nothing of that turn runs. A turn that stopped at the output limit gets one error per call. The error says that the call was cut off at 64,000 tokens and asks the model to make the call again in smaller pieces. The SDK's tolerant parser turns a cut-off input into a valid-looking object. A `str_replace` without `new_str` would then delete `old_str`, so the loop never runs such a call. After the tool results of a turn, the loop ends with `finished` and exit code 0 when this round's events hold a `finish` (`tools.round_events`).

#### Streaming and retries

`stream_turn` sends a turn with `client.beta.messages.stream` and waits for the final message. Nothing of a failed attempt enters the history. So in these cases the loop sends the same request again:

- The SDK raised `ValueError`, because it could not parse a tool input that eager streaming sent. The loop retries at most 2 times (`JSON_RETRIES`). Then it ends with `invalid_tool_json` and exit code 3.
- The stream broke off after it opened. The causes are an error event of type `rate_limit_error`, `api_error` or `overloaded_error`, a dropped connection, or a stream without a stop reason. The loop retries at most 3 times (`STREAM_RETRIES`), after 2 s, 4 s and 8 s. Then it ends with `api_error` and exit code 3.

An error before the stream opened ends the session at once with `api_error` and exit code 3, because the SDK retries such errors itself. An error event of another type also ends the session. The end line names the error's class, status, type, request ID and one of these labels:

| Error class | Label in the end line |
|---|---|
| `AuthenticationError` | `the API key was rejected` |
| `PermissionDeniedError` | `the key may not use this model or feature` |
| `NotFoundError` | `model or endpoint not found` |
| `BadRequestError` | `the API rejected the request` |
| `RequestTooLargeError` | `the request is too large (the images in the history)` |
| `RateLimitError` | `rate limited, also after the SDK's retries` |
| `InternalServerError` | `API server error, also after the SDK's retries` |
| `OverloadedError` | `API overloaded, also after the SDK's retries` |
| `APIStatusError` | `the API answered with an error status` |
| `APIConnectionError` | `could not reach the API, also after the SDK's retries` |

#### The refusal fallback

The requests ask for the server-side refusal fallback (`fallbacks: "default"`). When the model declines, the API lets a fallback model finish the turn, and the content holds a `fallback` block. The comments of `tools.PRICES` name Claude Opus 5 and Claude Opus 4.8 as the fallbacks that `default` picks. The README notes that these models cannot read Fable 5.2's thinking blocks, so a fallback turn runs without the earlier reasoning.

`echo_content` sends back only text and fallback blocks before the last `fallback` block. The declined model's thinking and tool calls never ran, and the API's echo rule leaves them out. A response whose stop reason is still `refusal` ends the session with exit code 2.

#### The cost estimate

`billed` prices each response in US dollars (USD). With a refusal fallback, the top-level usage covers only the attempt that produced the message, and `usage.iterations` lists every attempt. `billed` prices each attempt at its own model's prices. Without iterations, `billed` prices the usage at the response's model. A model that `PRICES` does not list gets the prices of the dearest one. A cache write counts as a 5-minute write unless `cache_creation` names 1-hour tokens.

| Model | Input | Output | Cache read | Cache write, 5 min and 1 h |
|---|---|---|---|---|
| `claude-opus-5-5` | 4.00 | 20.00 | 0.20 | 5.00 and 8.00 |
| `claude-fable-5-2` | 8.00 | 40.00 | 0.20 | 10.00 and 16.00 |
| `claude-opus-5` | 5.00 | 25.00 | 0.50 | 6.25 and 10.00 |
| `claude-opus-4-8` | 5.00 | 25.00 | 0.50 | 6.25 and 10.00 |

The prices are USD per million tokens. The API also bills the failed attempts that the loop sent again, but their usage is unknown. The end line counts them as `reissued`, and the trace then says that the cost is at least the printed value.

#### The log claude.jsonl

`Log` appends one JSON object per line to `S/session/claude.jsonl` and flushes each line. Each line has `t`, the time rounded to milliseconds, and `type`. JSON escapes every character above code point 127. So control, bidirectional and zero-width characters stay escaped for `cat` and `tail -f`. Each line is one write, so a signal cannot split a line.

| Type | Fields |
|---|---|
| `start` | `model`, `effort`, `betas`, `shell`, `max_tokens`, `image_side`, `system` (the path), `system_sha256` |
| `request` | `turn`, and `attempt` from the second attempt on |
| `retry` | `turn`, `attempt`, `error` (at most 1,000 characters) |
| `response` | `turn`, `id`, `model`, `stop_reason`, `stop_details`, `usage`, `seconds`, `blocks`, `cost_usd`, and `iterations` and `billed` after a fallback |
| `tool_result` | `turn`, `tool_use_id`, `name`, `seconds`, `is_error`, `output` (the first 4,000 characters) |
| `end` | `reason`, `exit_code`, `turns`, `totals`, `cost_usd`, `reissued`, and `message`, `error`, `stop_details` or `signal` |

The loop's standard output goes to `S/session/claude_stdout.log` as a short trace. The trace has one line per turn with its stop reason, time, model and tokens, one line per block and one line per tool result. Each traced text passes through `tools.printable` and stops at 200 or 300 characters.

#### Interrupts and exit codes

On the main thread, the loop turns SIGINT and SIGTERM into an `Interrupted` exception. `Interrupted` is a `BaseException`, so no tool's error handling swallows it. After the first signal, the loop ignores both signals while it stops the shell and closes the log. The loop then restores the old handlers.

| Exit code | End reason | `cli_exit` |
|---|---|---|
| 0 | a turn ended without tool calls, the context window filled, or `finish` ran in this round | `ended` |
| 1 | `error`: a bug or a missing session file, with the traceback in `stderr.log` | `exit 1` |
| 2 | `refusal` | `refusal` |
| 3 | `api_error`, `invalid_tool_json`, `pause_turn_limit` or `no_key` | `api_error` |
| 130 | `interrupted`, with the signal's name | `interrupted` |

### The manuals SYSTEM.md and AGENTS.md

`claude/SYSTEM.md` is the Claude agent's system prompt, and `codex/AGENTS.md` is the Codex agent's manual in its work folder. Both describe the same layout, rounds, helpers and LiDAR tools. Both say that every helper but `finish` ends its output with the seconds left before the deadline.

`SYSTEM.md` adds three parts. A section "Tools" explains the shell, the text editor and `view_image`, with the output cut, the 300 s limit and the lack of network. A section "Measured times" gives step times from 6 earlier sessions on one data-center GPU with a 600 s budget. `SYSTEM.md` also states that the session or the round ends right after a successful `finish`.

| Step | Measured time |
|---|---|
| a Blender script that inspects or edits the scene | 2 to 5 s |
| `export_glb` | about 5 s, off the clock |
| `review` | its export, then 27 to 30 s of rendering, median 29 s |
| one model turn, thinking included | median 4 s, and 9 in 10 turns under 15 s |
| from the end of one review to the end of the next | 47 to 74 s, median 51 s |
| `set_joint`, from one office chair session with a 900 s budget | 4.9 s |
| `review_articulation --states 5`, 35 renders | 53 s, of which a 5.4 s export is off the clock |

`AGENTS.md` tells the agent that `/work` is the only folder that it can write to. The Codex container also mounts `/session` read-write, because Codex keeps its settings and its last message there.

## The tool server and the helper commands

### The helper commands

The agent calls the **helper commands** by name in its shell. Each name in `/opt/harpor-agent/bin` is a short `sh` script that runs `harpor_tool.py` with the command's name. The chapter "The agent's helper commands and Blender scripts" describes each helper in full.

| Helper | Mode | What it does |
|---|---|---|
| `export_glb` | both | exports `candidate.blend` to `exports/NNN.glb`, off the clock |
| `review` | both | renders the original and the candidate under the same cameras, and gives a receipt |
| `checkpoint` | both | keeps a read-only copy of a reviewed GLB, labeled `needs_review` |
| `finish` | both | hands off a reviewed GLB with a verdict, a reason and up to 3 limitations |
| `set_joint` | articulation | sets or removes the joint of one part |
| `add_part` | articulation | cuts a part that the split missed out of another part |
| `move_faces` | articulation | moves faces from one part to another |
| `review_articulation` | articulation | renders every joint from lower to upper and tests for penetration |
| `simulate` | articulation | runs the host's check on the scene, off the clock |
| `lidar_sculpt` | LiDAR `sculpt` mode | makes one bounded LiDAR edit of `candidate.blend` in the agent's own Blender |

`lidar_sculpt` is the only helper that runs inside the agent's container. Every other helper goes through the tool server and runs on the host.

### The protocol

The client `harpor_tool.py` connects to the Unix socket in `HARPOR_TOOL_SOCKET`, by default `/opt/harpor-agent/sock/tools.sock`. The client sends one JSON line, `{"argv": [...]}`, and reads one JSON object, `{"output": TEXT, "code": EXIT}`, until the server closes the connection. The client prints the output and exits with the code. Without the socket, the client exits with a message that the helpers are not available and that the session is perhaps over.

`parse_request` accepts a list of 1 to 64 strings (`MAX_ARGS`), each of at most 4,096 characters (`MAX_ARG_CHARS`). The first string must be one of the nine names in `COMMANDS`. A request that breaks these rules, or a line that is not JSON, gets its reason and code 2. The server reads at most 524,288 bytes of the request line. The longest legal command, `add_part` with 6 planes, a seed and a source, has 51 arguments. The output that goes back stops at 16,384 characters (`MAX_OUTPUT_CHARS`).

### The server

`ToolServer(socket_path, work, control, blender)` serves the socket from a thread, with a poll interval of 0.05 s. The server handles one request at a time, because its server class has no threads per request. For each request, the server runs `python -m harpor.agent.tools ARGV` on the host with this environment:

| Variable | Value |
|---|---|
| `PYTHONPATH` | the repository |
| `PYTHONSAFEPATH` | `1` |
| `HARPOR_WORK` | `S/work` |
| `HARPOR_CONTROL` | `S/control` |
| `HARPOR_BLENDER` | the helper Blender command, joined as a shell line |

The helper runs from the repository and not from the work folder, with no standard input and with its standard error in its output. `python -m` puts its starting folder first on `sys.path`. A `json.py` or a `harpor/` package that the agent writes into `/work` would otherwise run on the host. `PYTHONSAFEPATH=1` keeps that folder off `sys.path` as well. A helper that a signal killed returns code 1.

Each helper runs in a session of its own. `stop` refuses new requests with `the session has ended` and code 1. `stop` then sends SIGTERM to the running helper, which kills its Blender group and exits. After 3 s (`TERM_GRACE_S`), `stop` kills the helper's process group, shuts the server down and removes the socket. Each round has its own server, because `stop` is final.

### The events log

Every helper call that changes state appends one event to `S/control/events.jsonl`. Each event has `time`, in Unix seconds, and `event`. The controller trusts these events and not the agent-writable copies in `work/`. An event that the agent writes into `work/` neither moves the deadline nor names a deliverable.

| Event | Fields | Writer |
|---|---|---|
| `round_start` | `round`, `kind` | `run_round` |
| `export_started` | `export` | `export_glb` |
| `export_done` | `export`, `seconds`, `ok`, `glb`, `blend_sha256`, `glb_sha256` | `export_glb` |
| `review` | `receipt`, `glb`, `sha256` | `review` |
| `review_articulation` | `receipt`, `glb`, `sha256`, `joints` | `review_articulation` |
| `simulate_started` | `simulate`, `glb` | `simulate` |
| `simulate_done` | `simulate`, `seconds`, `ok`, `glb`, `sha256`, `outcome`, `scope` | `simulate` |
| `checkpoint` | `glb`, `sha256`, `defect`, `receipt` | `checkpoint` |
| `finish` | `receipt`, `verdict`, `reason`, `limitations`, `glb`, `sha256` | `finish` |
| `joint`, `part`, `faces_moved` | the change, `ok` and details | `set_joint`, `add_part`, `move_faces` |

`tools.round_events` returns the events after the last `round_start`, or every event in a session without rounds. The deadline, the `finish` that ends a round and the round's deliverable come from these events only. File numbers, the export cache and receipts stay global, so an earlier round's receipt stays valid while its GLB is intact.

## Time: budget, deadline and watchdog

### Budgets

| Round | Budget | Constant |
|---|---|---|
| build, refinement | 900 s | `controller.BUDGET_S`, `agent_step.BUDGET_S` |
| build, articulation | 1,500 s | `agent_step.ARTICULATED_BUDGET_S` |
| repair | 450 s | `controller.REPAIR_BUDGET_S` |
| planning round (`replan`) | 300 s | `controller.ROUND_BUDGET_S` |

The budget counts the agent's reasoning, edits, reviews and the other helpers. Export time and `simulate` time run off the clock and move the deadline.

### The clock record and the agent's view

`run_agent` starts the clock with `tools.start_budget`. The host's record is `S/control/budget.json`, with `started_at` and `budget_s`. The agent's view is `S/work/run_budget.json`, which the host rewrites after every export and every `simulate`.

| Key | Content |
|---|---|
| `budget_s`, `started_at`, `started_at_iso` | the round's budget and start |
| `deadline`, `deadline_iso` | the deadline as Unix seconds and as text |
| `excluded_s` | the off-clock seconds of this round's finished runs, at most 600 |
| `exports`, `simulations` | `{export, seconds}` and `{simulate, seconds}` of each finished run |
| `export_timeout_s`, `simulate_timeout_s`, `max_excluded_s` | 180, 270 and 600 |
| `round`, `kind` | the round and its kind, in a session with rounds |

The host replaces the view atomically through a temporary file. The controller never reads `run_budget.json`, so an agent that edits the file gains no time.

### The deadline

`controller.deadline(t0, budget_s, events, now)` returns the controller's own deadline, `t0 + budget_s + excluded`, and the off-clock seconds `excluded`. The function reads this round's events and counts two kinds of off-clock runs (`tools.OFF_CLOCK`):

| Kind | Events | Cap of one run |
|---|---|---|
| `export` | `export_started`, `export_done` | 180 s (`EXPORT_TIMEOUT_S`) |
| `simulate` | `simulate_started`, `simulate_done` | 270 s (`SIMULATE_TIMEOUT_S`) |

Each finished run adds its `seconds`, clipped to the range from 0 to its cap. The tool server runs one request at a time, so only the newest started run without its `_done` event can still run. That run adds the time from its start to now, clipped to its cap, so the clock pauses during the run. The total stops at 600 s per round (`MAX_EXCLUDED_S`). A value that is not a finite number counts as 0, so a bad events line cannot stop the clock.

`simulate` exports first, and that export counts as an export. The check after the export counts as `simulate`. The check gets 270 s less the export's time, but at least 30 s (`SIMULATE_MIN_S`). The whole `simulate` stays under the Claude shell's 300 s command limit, so a helper left running cannot hold the tool server.

### The watchdog

`run_agent(root, cmd, env, budget_s, poll_s=0.5, kill_after_s=5.0, finish_wait_s=3.0)` runs the agent in its own process group.

| Agent | Working folder | Standard input | Standard output |
|---|---|---|---|
| Codex | `S/work` | `S/session/prompt.txt` | `S/session/codex.jsonl` |
| Claude | the repository | `/dev/null` | `S/session/claude_stdout.log` |

Both agents write standard error to `S/session/stderr.log`. The Claude loop reads the prompt and writes `claude.jsonl` itself. Every 0.5 s, the watchdog reads this round's events and tests two conditions:

1. Once a `finish` event appears, the watchdog waits 3 s (`finish_wait_s`) and then stops the agent. The exit is `finish_sigint` or `finish_killed`.
2. When the time passes the deadline, the watchdog stops the agent. The exit is `deadline_sigint` or `deadline_killed`.

To stop the agent, the watchdog sends SIGINT to the group and waits 5 s (`kill_after_s`). An agent that still runs then gets SIGKILL. Under Apptainer the container has its own PID namespace, so the group signal also ends processes that the agent started in a new session. The watchdog always kills the group on the way out, also when the watchdog itself fails. An agent that ends by itself gives the exit `exited`.

`run_agent` returns `exit`, `returncode`, `started_at`, `ended_at`, `wall_s`, `budget_s`, `excluded_s` and `deadline_s`. The value `deadline_s` is the final deadline minus the start.

## Before the clock: candidate.blend and the previews

`run_session` runs two Blender jobs in the helper Blender container before the first round. Neither job counts against a budget.

1. `build_candidate` runs `make_candidate.py`. The script imports `work/original/original.glb` with Blender's stock glTF importer, packs the images and saves `work/candidate.blend`. The log goes to `control/candidate.log`, and the job has 300 s. The result records the outcome as `candidate_built`.
2. `make_previews` renders the original under every input camera and from 6 orbit views into `work/original/previews/`, with a `sheet.png` of all of them. The job writes its arguments to `previews/args.json`, runs `review.py` and removes the arguments file. The log goes to `control/previews.log`, and the job has 300 s. The result records `previews_built`, which needs a zero exit and `sheet.png`.

After the render, `make_previews` builds the LiDAR baseline with `lidar_geometry.baseline`, which uses the render's crop windows. A failure of the baseline goes into `previews.log`, and the review and the host's check build the baseline again. The refinement prompt asks the agent to inspect the previews. A failed `build_candidate` does not stop the session, but the helpers then report that `candidate.blend` is missing.

## Rounds

### When a session runs in rounds

A session runs in **rounds** when `control/rounds.json` exists (`has_rounds`). The web app always prepares a session with `rounds=True`. A session without the file runs one agent once, as a session by hand or in a test does. The design follows PhysAg3D's repair loop (paper sections A.3 and A.4).

Each round is a new agent process with its own tool server, budget and deadline. The new agent has no memory of the other rounds, so its prompt carries the whole task. `candidate.blend` and every other file of `work/` carry over from one round to the next.

### The order of the rounds

| Kind | Budget | Counts as a build | What the agent does |
|---|---|---|---|
| `build` | 900 s, or 1,500 s for an articulation | yes | the first round |
| `repair` | 450 s | yes | repairs the findings of the last check |
| `replan` | 300 s | no | writes `plan.md`, while every helper is refused |

`next_round(rounds)` picks the next kind from the records of the rounds so far:

1. After a `replan`, the next round is always a `repair`.
2. After a pass, or after a round with scope `none`, no round follows. Scope `none` means that no agent action can help.
3. After 3 builds (`MAX_BUILDS`), no round follows. Builds and repairs count, and a planning round does not.
4. After a structural scope, the next round is a `replan`, once per session. Structural findings occur only in an articulation.
5. In every other case, the next round is a `repair`.

A refinement has at most 3 rounds and 900 + 450 + 450 = 1,800 s of agent time. An articulation has at most 4 rounds, such as build, replan, repair and repair, with 1,500 + 300 + 450 + 450 = 2,700 s. Each build and repair can add up to 600 s off the clock.

### How a round starts

`run_round(root, cmd, env, blender, sock_dir, n, kind, prompt, watchdog)` runs round n in these steps:

1. For n > 1, `start_round` moves the files of round n − 1 out of `session/` and writes the new prompt.
2. `run_round` logs `round_start` with the number and the kind. Every round-scoped reader starts at this event.
3. `run_round` sets the budget: `watchdog["budget_s"]` for a build, else `ROUND_BUDGET_S` of the kind.
4. `run_round` starts a new tool server on `sock_dir/tools.sock`.
5. `run_round` runs the agent with `run_agent` and stops the server in a `finally` block.

`start_round` moves `codex.jsonl`, `claude.jsonl`, `stderr.log`, `claude_stdout.log`, `last_message.txt` and `prompt.txt` into `session/rounds/NN/` with `os.replace`. NN is n − 1 with two digits. Then `start_round` writes `session/prompt.txt`, and for Codex `codex_home/config.toml` and `work/AGENTS.md`, again from the repository.

The agent can put a link at any of these names. `os.replace` moves a link and not its target, and `write_text` replaces a link instead of writing through it. `session/rounds` and `codex_home` must be real folders, else the round stops. So an edit that an agent makes to these files does not reach the next agent.

### How a round ends

A round ends when the agent exits, 3 s after a `finish`, or at its deadline. The tool server then stops and kills any running helper. A `finish` of an earlier round does not end the current round, because the watchdog and the Claude loop read only this round's events.

After a build or a repair, `check_round` runs the host's checks. A planning round gets no check. After every round, `round_record` adds the round to the list of rounds, and `evidence.write` rewrites `control/evidence.json`. A session that stops therefore keeps the evidence of the rounds that ran.

### The prompts of each round

| Round | Prompt |
|---|---|
| refinement build | `refinement_prompt.md` with its edits, the LiDAR part, `GUIDANCE` |
| refinement repair | the same prompt, the LiDAR part, a repair paragraph, the best candidate, the feedback, `GUIDANCE` |
| articulation build | `articulation_prompt.md` with the build budget, the LiDAR part, `GUIDANCE`, the judge's guidance |
| articulation repair | the articulation prompt with 450 s, the LiDAR part, `repair_prompt.md`, `GUIDANCE`, the judge's guidance |
| planning round | `replan_prompt.md`, and the judge's guidance when the judge runs |

`physics_review.prepare` appends the judge's guidance to the first prompt of an articulation. `run_rounds` appends it to each later prompt while `control/physics/config.json` exists. The guidance tells the agent that the host simulates settling and each joint's motion and asks a vision-language model (VLM) to judge the frames. It also says that a failed judgment feeds a repair round.

#### The refinement prompt

`refinement_prompt.md` is Prompt 1 of GATOR (arXiv 2610.11215v1, appendix A.4), byte for byte, under the CC BY 4.0 license. The prompt tells the agent these things:

- The deliverable is the selected GLB, not a report, a gallery or an audit. The agent finishes when the important supported work is done, not when the clock runs out.
- The agent reads `/work/run_budget.json` at launch. The 900 s ceiling is an emergency limit, not a target, and the recorded deadline is authoritative.
- Export, its import checks and publication run outside the budget. The agent saves a packed `.blend` after each material improvement and exports with the helper.
- The agent batches compatible repairs, reviews each material candidate and keeps the earlier reviewed candidate when a correction regresses.
- The agent keeps the native origin, orientation and numeric scale. Blender's glTF axis conversion applies exactly once, and the agent does not refit, resize or floor-snap the object.
- The agent completes missing legs, supports, handles, rotors and appendages from contours, attachment sites and symmetry. It invents no internals, no unreadable lettering and no brands.
- Strainers, whisks and baskets need real wire gaps, which `review --clay` shows.
- A texture repair treats geometry, texture coordinates, base color, normals, roughness and baked lighting as separate errors.
- The agent uses the review helper and writes no new validation, rendering or report scripts.
- The agent calls `checkpoint` before another revision. The agent calls `finish` with a receipt, a verdict, one short reason and at most three limitations, as its final action.

#### The articulation prompt

`articulation_prompt.md` asks for a joint for every part that can move, and for a reviewed GLB with the joints inside. Its sections give these rules:

- Inputs: the fields of `input/parts.json` (parts, boxes, seams and requirements), the manifest, the photos and the previews. Blender world coordinates are frame W.
- Budget: the sentence `The budget is 900 seconds`, which `load` replaces with the build budget. `set_joint`, `add_part`, `move_faces` and the review renders count, but `export_glb` and `simulate` do not.
- Rules from refinement: the agent never moves, rotates, scales or renames a part object, keeps every part visible and checkpoints before a revision.
- Joints: the agent uses `set_joint` and computes every origin and axis in Python from `parts.json`, never from an image. The prompt gives rules for doors, lids, laptop screens, drawers, wheels, swivel casters, the sign of an axis and the range.
- Geometry: the agent changes geometry only where the joints need it, such as the cavity of a drawer.
- Parts that the split missed or got wrong: the agent uses `add_part` with the requirement's `reserve` name, and `move_faces`.
- Wheels and casters: a wheel's part holds only the tire, the rim and the hub. A face rule over 36 sectors of 10 degrees finds the wheel's faces.
- Review and requirements: the agent runs `review_articulation` and fixes any penetration. The requirements cannot change, and the agent runs `simulate` before `finish`.
- Hand-off: the verdict is `articulated`, `unchanged` or `needs_review`.

The chapter "Articulated objects" explains these rules.

#### The repair prompts

`round_prompt` builds the prompt of every round after the first. A refinement's repair adds one paragraph to the refinement prompt and its LiDAR part. The paragraph gives the round's budget, and it says that the deadline in `run_budget.json` takes precedence. It tells the agent to continue from `candidate.blend` and to inspect the host's check in `evidence/round_NN.json`. The agent then fixes the reported defects, reviews, and finishes `complete`, or `unchanged` when no repair is supported. A sentence on the best candidate and the host's feedback close the text.

An articulation's repair is the articulation prompt with the budget sentence set to 450 s, the LiDAR part and `repair_prompt.md`. The template tells the agent these things:

- The round is a new agent, and `candidate.blend` is the last round's saved work and the starting point.
- The findings follow, and the evidence file holds the details per requirement.
- A `part_missing` finding names a part that the agent creates with `add_part` under the given name.
- The requirements cannot change. A span target (`min_span`) is an estimate from one photo. A shorter range still passes as reduced while it keeps a fifth of the target and 10 degrees.
- The agent narrows a range that is blocked (`range_blocked`, `tracking`) and never widens a range through other parts.
- The agent runs `simulate` before `finish`.

Only the repair right after a planning round gets the sentence `PLAN`. That sentence says that the planning round wrote `/work/plan.md` from the same check, and that the agent follows it. A later repair has the feedback of a newer check, so its prompt does not send the agent to the old plan.

#### The planning prompt

The planning prompt is `replan_prompt.md` alone. The template tells the agent that a finding needs a new plan, not a small repair. Its examples are a missing part, a wrong joint type, a wrong parent and an invalid joint tree. Further examples are a part that lies in another part at rest or cannot move, and a lost surface. The agent must leave `candidate.blend` as it is, because the host refuses every helper in this round.

The agent reads the findings, `parts.json`, the manifest, the photos and the previews, and it can inspect `candidate.blend` with a Blender script. Then the agent writes `/work/plan.md`. For each finding, the plan gives its cause and its fix. A fix names the part, its parent, the joint type, the origin and axis in W, and the range. `GUIDANCE` is not added, because `GUIDANCE` asks for repairs.

`tools.main` refuses every helper in a planning round with `CMD refused: this is a planning round, in which no helper runs; write your plan to /work/plan.md and stop`. So a planning round makes no export, no receipt and no off-clock time. No agent can end a planning round with `finish`, so the round ends when the agent stops or at the deadline.

#### The shared parts

`_best(best)` writes the sentence on the best stored candidate so far. With no stored candidate, the sentence says that no valid candidate exists yet. Otherwise it names `/work/GLB` and the round. It adds either whether the check passed, or how many required requirements pass. It tells the agent how to go back to that GLB: start an empty scene, import the GLB, pack the images and save `/work/candidate.blend`.

`best_candidate` gives the path relative to `work/`. An `unchanged` pick points to `original/original.glb`, the agent's copy of the same bytes, because the container does not see `S/original.glb`.

`GUIDANCE` tells the agent that the session runs in rounds. It says that the host compares each candidate with the original and writes the check to `evidence/round_NN.json`. It adds that a failed check feeds a repair round. It asks the agent to preserve the photographed object and not to change its scale.

`lidar_text` adds the LiDAR part of the effective mode. `LIDAR_INSPECT` points to the host's LiDAR summary and overlays as evidence only, and it says that the sculpt helper is off. `LIDAR_SCULPT` explains the repair regions and a five-step workflow with `review`, `lidar_sculpt`, `checkpoint` and `finish`.

In an articulation, `LIDAR_PARTS` adds three rules. The host scores the returns with every joint at 0, the agent sculpts one part at a time, and the verdict is `articulated`. The modes `off` and `unavailable` add nothing. The chapter "Host checks, the judge and LiDAR geometry" explains the LiDAR geometry.

#### The CHANGES path edits

The agent never reads the prompt files directly. `prompts.load` applies the list `CHANGES`, which records each edit with its reason. `load` raises `ValueError` when an old text does not occur exactly once.

| Old text | New text | Reason |
|---|---|---|
| `Read work/run_budget.json at launch.` | `Read /work/run_budget.json at launch.` | the CLI runs in the work folder at `/work`, so `work/` would point to `/work/work` |
| `The full ten-minute (600-second) work` | `The full fifteen-minute (900-second) work` | HARPOR gives a build round 900 s, and `run_budget.json` stays the authority |

The articulation prompt has no edits. When `load` gets a budget, it replaces the sentence `The budget is 900 seconds` with the round's budget, and that sentence must also occur exactly once.

### The end of a round: check_round

`check_round(root, n, kind)` runs on the host after each build and each repair. Each step runs through `_host_step`, which turns an exception or a text `SystemExit` into an error of the round. An integer `SystemExit`, such as Cancel's exit 143, still ends the session.

1. `select_deliverable` picks the round's GLB from this round's events.
2. `store_candidate` stores the pick as the next version in `control/candidates`.
3. `validate.check` tests the stored copy against `S/original.glb`. In an articulation, the call pins the reference ranges in `control/ranges.json`. For an `unchanged` pick, the check reads `S/original.glb`, the host's own copy. An articulation's `unchanged` pick is not stored, and its missing joints tell the next agent what is open.
4. In an articulation with the judge, `physics_review.check` judges the candidate, and `physics_review.apply` merges the verdict. The judge can fail a round, but it cannot pass a round that a numerical check failed.
5. `validate.round_report` adds the round's own findings: `validation_error` per failed step, `no_candidate` without a valid GLB, and `not_finished` when the verdict does not finish the round.
6. A copy of the report goes to `work/evidence/round_NN.json` for the next agent, and into the candidate's `report.json`. A write that fails becomes an error of the round.
7. The LiDAR evidence can show that the round's `finish` is demonstrably worse. Then `check_checkpoints` stores and tests the round's earlier checkpoints, newest first, until one is not worse.

`check_round` returns `{pick, rejected, version, sha256, report}`. The chapter "Host checks, the judge and LiDAR geometry" describes `validate.check`, the surface comparison, the judge and the LiDAR scoring. A refinement's check compares the candidate's surface with the original and, with LiDAR evidence, scores the candidate on reserved returns. An articulation's check also tests the joints, sweeps each hinge and slide for clearance, runs MuJoCo and assesses every requirement.

The surface comparison (`harpor.agent.surface`) measures how much of the original's native surface a candidate keeps. A refinement round passes when no finding that counts is left. Surface findings are report only and never count. A round's scope is `structural` with a structural finding, else `local` with a local finding, else `none`. `validate.feedback` turns the report into at most 6,000 characters for the next prompt, with structural findings first and report-only findings last.

### Failures of the loop

`run_rounds` keeps the rounds that ran when the loop itself fails. After at least one round, a text `SystemExit` or any exception prints `rounds stopped after round N: ...` to standard error and ends the loop. The session then picks its deliverable from the stored candidates and writes `result.json`. A failure before any round ran propagates, and so does an integer `SystemExit` such as Cancel's. A retry of the job deletes the session folder, so `result.json` comes only at the end.

## Choosing the deliverable

### The validity of a GLB: check_glb

`check_glb(path)` tests validity as paper section A.4 describes, without a quality filter. The function reads the file once without following a symbolic link (`tools.read_file`, at most 2 GiB). It returns None, or the first reason in this order:

| Test | Reason |
|---|---|
| the header names binary glTF 2.0 with a JSON chunk | `unparsable: not a binary glTF 2.0 file` |
| the JSON chunk parses | `unparsable: ...` |
| the file has at least one mesh primitive | `no meshes` |
| every primitive names a valid material | `no materials: a primitive has no material` |
| trimesh imports the file again | `re-import failed: ...` |
| the import holds geometry | `re-import has no meshes` |
| every vertex and every node transform is finite | `non-finite vertices` |
| no material image has more than 8192 × 8192 pixels | `image too large: ...` |
| the nodes form trees, as glTF requires | `bad nodes: ...` |
| a GLB with joints holds a valid joint tree | `bad joints: ...`, with at most 3 problems |

The node transforms count, because the GLB carries the pose. A GLB without joints is not tested for joints.

### The size: check_size

`check_size(path, original)` refuses a GLB that a unit slip in Blender scaled. Both GLBs are in frame W with glTF axes and the same units, so their box sides compare one to one. The function measures each box after the node transforms. The function leaves out a side under 1% of the original's longest side, because a flat original's thin side says nothing.

- When every kept side grew by more than 2 times, the reason is `wrong size: every side of its box is at least R times the original's (over 2.0)`.
- When every kept side shrank below 0.5 times, the reason is `wrong size: every side of its box is at most R times the original's (under 0.5)`.
- A box that cannot be measured gives `size not checked: ...`, and the controller rejects that GLB too.

A unit slip, such as 2.54 for inches, scales every side by the same factor. A repair seldom changes every side that much. Synthetic tests used view tilts up to 30 degrees. They tested legs under a desk or stool top, splayed stool legs and a long pan handle. These repairs changed the shortest side by at most 1.4 times.

A window of 0.8 to 1.25 refused those repairs, so the window is 0.5 to 2. The teddy run of the README changed its sides by under 1.5%. The `finish` helper applies the same test, so the agent sees the reason while it can still fix the slip.

### The fallback order of one round: select_deliverable

`select_deliverable(root, mode)` picks one round's GLB in the **fallback order**: the `finish` GLB, the newest valid checkpoint, the newest valid export, and then the unchanged original. The candidates come only from the helpers' events of this round. Each GLB must still have the sha256 that its event logged. For an export, that sha256 is the hash of the bytes that Blender wrote. A file that the agent wrote into `work/` by other means is never delivered.

1. The last `finish` event comes first. The function rejects a verdict that the mode does not know. The verdict `unchanged` returns `S/original.glb`, the host's copy, whatever the agent did to its own copy. Any other verdict needs a valid GLB.
2. The checkpoints follow, newest first. A valid checkpoint gives the verdict `needs_review`, with its defect as the reason.
3. The exports with `ok` follow, newest first. A valid export gives `needs_review` with the reason `uninspected export recovered; the session ended without finish`.
4. The last choice is `S/original.glb`, with the source and the verdict `fallback_original` and the reason `no valid agent output; the unchanged original is returned`.

A GLB is valid when its sha256 matches, `check_glb` passes and `check_size` passes. A changed file gives `changed after LABEL`, and a missing or irregular file gives `missing or not a regular file after LABEL`. Each refusal adds `{from, glb, why}` to the list `rejected`. No agent process runs at this point, so the checks read the same bytes as the hash test.

### Stored candidates: store_candidate

The work folder stays the agent's, and earlier candidates must stay available when a revision fails (paper section A.3). `store_candidate(root, n, kind, pick)` keeps the pick of build or repair round n as the next version in `control/candidates`:

- `vNN/candidate.glb` is a read-only copy with mode 0444, created exclusively. The function reads the GLB once, and every later step reads the copy.
- `vNN/report.json` is the record `{version, round, kind, glb, from, sha256, source, agent_verdict, reason, limitations, report}`. `check_round` fills `report` with the round's report.

Each round gets its own version, also with the bytes of an earlier version, so each version keeps its own verdict. The function stores no `fallback_original` pick, because that pick is no agent's GLB. It stores no `unchanged` pick of an articulation, because `S/original.glb` holds no joints. It stores a refinement's `unchanged` pick, because the host's check can pass `S/original.glb`.

### Eligibility, rank and selection

A **stored candidate** is a version in `control/candidates`. `select_candidate(root, last)` delivers the best eligible stored candidate (paper section A.6). A stored candidate is **eligible** when four conditions hold:

1. Its copy still has its sha256. Otherwise the reason is `changed after it was stored`, or `missing or not a regular file`.
2. The LiDAR check of its own bytes did not find it worse than the original in `sculpt` mode. Otherwise the reason is `the host's LiDAR check found it worse than the original on reserved returns`.
3. The copy passes `check_glb`.
4. The copy passes `check_size`.

Surface findings never make a candidate ineligible. `ranking` sorts the eligible candidates by `rank`, highest first, and lists the others with their reasons. The rank compares these terms in order (`RANK`):

| Term | Meaning |
|---|---|
| `round outcome pass` | the round passed, with a report of the candidate's own bytes |
| `required requirements passing` | required requirements with a link that pass with a trajectory of at least 3 states |
| `LiDAR regions resolved` | the host-verifiable LiDAR regions that the candidate resolved |
| `LiDAR gain` | the mean gain on those regions, in whole multiples of the range tolerance |
| `source not an export` | a `finish` or a checkpoint beats an uninspected export |
| `version` | a later version beats an earlier one |

A passing round always wins. The rank puts the pass ahead of paper section A.6's order on purpose, because that order would let a reviewed failure beat a later pass. A refinement has no requirements, so its second term is 0. Without LiDAR evidence, both LiDAR terms are 0, and a gain inside the tolerance is a tie. `why_first` names the first term in which the winner beats the runner-up, such as `first of 2 eligible candidates; it beats v01 on round outcome pass`.

The winner becomes the deliverable from its copy in `control/candidates`, and `source` keeps the candidate's value:

- When the winner's round passed, the verdict is the agent's verdict in a refinement, or `articulated` in an articulation. The pick keeps the agent's reason and limitations.
- Otherwise the verdict is `needs_review`, and `review_note` writes the reason and the limitations without the agent's text.

`review_note` writes a reason such as `the host's check of candidate v03 (round 3) did not pass: requirements not met: r1 fail; open: joint_missing, not_finished`. The limitations are the first 3 distinct counting findings, structural first, each as `code: requirement R, link L`.

Without an eligible candidate, the deliverable is `S/original.glb` as `fallback_original`, the paper's static fallback. When the last build or repair's pick has the verdict `unchanged`, that pick stays instead. When stored candidates exist but the LiDAR check found them worse, the reason says how many. `select_candidate` also returns `selected` for the evidence.

## The records

### result.json

`run_session` writes `S/result.json`. `run_container_session` then adds `key_found_in` and writes the file again.

| Key | When | Content |
|---|---|---|
| `mode`, `agent`, `model`, `effort` | always | the session's mode and `agent.json` |
| `source` | always | `finish`, `checkpoint`, `export` or `fallback_original` |
| `verdict` | always | `complete`, `unchanged`, `articulated`, `needs_review` or `fallback_original` |
| `reason`, `limitations` | always | the agent's text, or the host's text for `needs_review` and fallbacks |
| `glb`, `sha256` | always | the deliverable's path relative to S, and its hash |
| `exit`, `returncode`, `cli_exit` | always | the last round's exit, return code and code name |
| `timings` | always | `started_at` and `ended_at`, and the sums of `wall_s`, `budget_s`, `excluded_s` and `deadline_s` |
| `counts` | always | `exports`, `reviews`, `checkpoints`, and in an articulation `joints`, `parts_added`, `faces_moved`, `articulation_reviews` |
| `rejected` | always | `{from, glb, why}` of each refused GLB and each ineligible candidate |
| `candidate_built`, `previews_built` | always | whether the two Blender jobs succeeded |
| `network_commands` | always | up to 5 shell commands that look like network use |
| `surface` | always | the surface comparison of the deliverable with `S/original.glb`, report only |
| `joints_delivered`, `simulations` | articulation | the joints in the deliverable, and the successful `simulate` runs |
| `rounds`, `candidate` | rounds | the round records, and the delivered stored candidate |
| `requirements`, `reduced`, `judge` | articulation in rounds | outcome counts, reduced ranges and the judge's verdict |
| `lidar_geometry` | with a LiDAR manifest | `requested`, `effective`, `status` and `reason` |
| `turns`, `tokens`, `cost_usd`, `end_reason` | Claude | the usage of every round |
| `key_found_in` | after `run_container_session` | the files under S that hold an API key |

`counts` counts events of every round: `export_done` with `ok`, `review`, `checkpoint`, `joint`, `part`, `faces_moved` and `review_articulation`. An event without `ok` counts. `joints` counts `set_joint` changes, while `joints_delivered` counts the joints in the delivered GLB.

`candidate` is `{version, round, kind, from, agent_verdict, outcome, why}`, or null. `requirements` counts `pass`, `fail`, `inconclusive` and `unassessed` among the requirement outcomes. The counts come from the delivered candidate's check, or else from the last round's check. `reduced` lists `{requirement, link, span, target, share}` for each requirement that passed with less than its span target.

### The round records

| Key | Content |
|---|---|
| `round`, `kind` | the number and the kind |
| `budget_s`, `exit`, `wall_s` | from `run_agent` |
| `candidate` | `{version, source, verdict, glb, sha256}` of the round's pick, or null |
| `outcome`, `scope` | of the round's report, or null for a planning round |
| `findings` | each finding with only `code`, `requirement`, `link`, `measured` and `expected` |

No finding's `why` reaches `result.json`, because `why` can hold the agent's text. A pick that was not stored has `version` null. A planning round has no candidate, no outcome, no scope and no findings.

### control/evidence.json

`evidence.write` writes `S/control/evidence.json` after every round, and once more with the choice of the deliverable. The evidence holds no trajectory, and its parts follow the paper's representation.

| Key | Content |
|---|---|
| `version` | 4 |
| `object` | the manifest's `source` |
| `diagonal_m` | the diagonal of the box of `S/original.glb` after the node transforms, or null |
| `requirements` | the requirements of `control/parts.json`, empty for a refinement |
| `candidates` | one entry per stored candidate, oldest first |
| `rounds` | the round records of `result.json` |
| `selected` | the choice, null until the session ends |
| `lidar` | the session's LiDAR geometry, null without it |

Each candidate entry has the keys of the stored record: `version`, `round`, `kind`, `glb`, `from`, `sha256`, `source`, `agent_verdict`, `reason` and `limitations`. The entry adds the round's `surface`, `findings`, `errors`, `scope`, `outcome` and `lidar`. An articulation's entry also adds these keys:

- `runtime`: MuJoCo's runtime configuration.
- `mechanisms`: the joints m1, m2 and so on, each with `link`, `parent`, `type`, `origin_w`, `axis_w`, `range` and `reference_range`.
- `entities`: the links.
- `gamma`: per found requirement, its mechanism, its link and the kept native area `faces_area_m2`.
- `records`: each requirement's record, all `unassessed` when the check never ended.
- `physics_review`: the judge's verdict.

`selected` holds `version`, `verdict`, `why`, `rank`, `ineligible` and `unresolved`. `rank` lists each eligible version with its rank, best first. The session's `lidar` entry holds the modes, the status, the reason, the evidence key, the settings, the split, the groups, the views and the baseline. Once the deliverable is chosen, `lidar.winner` holds the winner's version, hash, evidence key, status, regions, resolved targets, gain and reason.

### Logs, usage and cost accounting

`round_logs` lists the agent's log of each round: those in `session/rounds/NN/` in order, then the log in `session/`. The function lists the folders instead of counting the rounds. The reason is that `start_round` moves the previous log before anything of the new round can fail.

`shell_commands(log)` collects the shell commands of a log, each counted once by its ID. From a Codex log, the function takes the `command_execution` items, which Codex logs when they start and when they end. From a Claude log, it takes the bash calls of response lines whose stop reason is `tool_use`, after the last `fallback` block. Those calls are the calls that the loop ran.

`network_commands(*logs)` returns up to 5 commands, each cut to 200 characters, that match `NETWORK`. The pattern matches a package install. That is `pip`, `pip3`, `pipx`, `conda`, `mamba`, `micromamba`, `apt` or `apt-get` with a subcommand. The tools `npm`, `pnpm`, `yarn`, `poetry` and `uv` count too, and the subcommand is `install`, `add`, `download` or `i`.

The pattern also matches `curl`, `wget` or `aria2c` with a flag or a URL, and `git` with `clone`, `fetch`, `pull`, `ls-remote` or `submodule`. Python calls such as `urllib.request`, `urlopen(`, `urlretrieve(`, `requests.get(`, `requests.post(` and `http.client` match too. A tool name must follow a space, a quote or a shell operator, so `/work/venv/bin/pip install` does not match. Nothing in the Codex container blocks these commands, so the list only records them. The function reads each log alone, because a new agent can use the same IDs again.

`claude_usage(*logs)` sums `turns`, the four token totals and `cost_usd` over the rounds, rounded to 4 decimals. It takes the `end_reason` of the last round. `log_usage` reads each log's `end` line. A killed agent leaves no end line. The function then sums the response lines: their `billed` tokens, or else their `usage`, and their own `cost_usd`.

`find_key(root, key_file)` lists the files under S that hold any key of the key file, and it never prints a key. `read_keys` takes every `OPENAI_API_KEY=` and `ANTHROPIC_API_KEY=` value, because one file can hold both and the Codex container gets all of them. Only keys of at least 16 characters count.

`has_key` reads each regular file in chunks of 50 MiB. It keeps the last bytes of each chunk, so a key across two chunks is found. `has_key` skips symbolic links, pipes and devices. The files in `key_found_in` must not be shared, and `steps.agent_glb` never delivers one.

## Failure paths

| Failure | What happens | What the user sees |
|---|---|---|
| unknown agent, missing key file, bad flag value | the stage stops before the session | the stage fails with the message |
| articulation without `parts.json` or a working `HARPOR_MUJOCO` | the stage stops before the session | the stage fails with the message |
| key file without `ANTHROPIC_API_KEY` | each round's loop ends with `no_key`, exit code 3 | three quick rounds, then `fallback_original` |
| Claude refusal | the turn runs nothing, exit code 2 | the round's checkpoint, export or original, then a repair round |
| API error, broken stream, bad tool input, pause limit | exit code 3 after the retries | as for a refusal, with the label in `claude.jsonl` |
| a crash of the Claude loop | exit code 1, traceback in `stderr.log` | as for a refusal |
| the agent runs past its deadline | SIGINT, then SIGKILL after 5 s | `deadline_sigint` or `deadline_killed` |
| the agent goes on after `finish` | SIGINT 3 s after `finish`, then SIGKILL | `finish_sigint` or `finish_killed` |
| edited `run_budget.json`, events written in `work/` | ignored | the deadline does not move |
| an invalid, changed or wrong-size GLB | rejected, and the fallback order goes on | an entry in `rejected` |
| no valid GLB in a round | `no_candidate`, a local finding | a repair round, then `fallback_original` |
| a host step fails | `validation_error`, a local finding | a repair round |
| MuJoCo cannot run | `sim_unavailable`, scope `none` | the rounds end |
| the watchdog or the loop fails | the agent's group is killed | the stage fails in round 1, else the rounds that ran deliver |
| a key in a file under S | `key_found_in` | a warning, and that GLB is never delivered |
| Cancel | exit code 143 | no `J/agent/result.json`, but `J/agent/evidence.json` stays |

## Tests

`tests/test_agent_controller.py` drives whole sessions through the controller and its tool server, with `harpor.agent.fake_agent` in place of the agent and Blender. The tests verify these behaviors:

- The fallback order: `finish`, a checkpoint over a newer export, an export, and the original. The controller rejects unparsable, changed, non-finite, materialless and wrong-size GLBs, and it never delivers a GLB written without `export_glb`.
- The deadline: SIGINT, then SIGKILL after the grace, and the pause and the caps of export and `simulate` time. Forged events and an edited budget file have no effect.
- The end 3 s after `finish`, a helper stopped with the session, the time-left line of every helper, and atomic budget writes.
- The tool server's limits, its refusal of unknown commands, and its import guard against a planted `json.py` or `harpor/` package.
- The Apptainer, Codex and Claude shell commands, also against the command block of the README, and the DNS binds of the Codex container only.
- A Claude session through the launcher with a scripted client. The tests verify the requests, the append-only history and the cost, and that the key is in no file but its own.
- `find_key` in big files, with quoted keys and with both keys in one file, and the usage sums per round.
- The rounds: a repair after a local failure, the cap of 3 builds, the rank and an earlier candidate after a regression. Further tests cover `unchanged` picks, a planning round with its refused helpers, and the plan sentence.
- The evidence after a failed loop, Cancel in round 2, the link handling of `start_round`, and a MuJoCo outage that ends the rounds.

`tests/test_claude_agent.py` tests the loop with a fake client and a host shell. It verifies the request parameters, the persistent shell, each stop reason, the refusal, the pause limit, the fallback echo and the cost per attempt. It also verifies the retries of tool input and of streams with their backoff, and the API error labels. One test makes sure that only a `finish` of the current round ends the loop. Further tests cover the editor's confinement, symbolic link races, image downscaling, the image budget and key redaction. Signal tests send SIGINT and SIGTERM during a request and during a command, and some tests run the real SDK over a mock HTTP transport.

`tests/test_docker_sandbox.py` tests the docker sandbox with a fake docker command. It verifies the argument lists of the Codex container, the Claude shell and the helper Blender. It also verifies the path mapping to `HARPOR_HOST_DATA` and the refusal of other paths. Three tests show that `docker_guard.py` removes a container after a normal exit and after a kill of its process group. They also show that the guardian holds no copy of the caller's pipe.

`harpor/agent/fake_agent.py` is the tests' scripted stand-in. With a script file, it runs a list of actions in the work folder. The actions save a fake scene, write a GLB directly, or call a helper through the socket with the newest receipt. Other actions start a helper without waiting, write a file, sleep, ignore SIGINT or crash with exit code 3. The last actions copy the prompt from standard input, use a GLB as the scene, sculpt and roll back. A script `{"rounds": [...]}` gives each round its own list, chosen by `round` in `run_budget.json`.

With `--blender`, the module stands in for Blender and follows the file contracts of the Blender scripts. With `--sim`, it stands in for the python of `envs/mujoco` and writes a report with the outcomes of `HARPOR_FAKE_SIM`. Its GLB kinds are `good`, `nan`, `no_material`, `garbage` and `parts`.
