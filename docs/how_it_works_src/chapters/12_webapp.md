# The web app server, the job runner and the command line

HARPOR turns one upload into a simulation-ready object. The upload is a phone video, a rosbag or a Stray Scanner
capture. Three programs drive a job from the upload to its `results.zip`. The **web app server** answers the
browser. The **Runner** runs the stages of every job as separate processes. The **terminal command** drives the
server's own code without a browser and without a port.

This chapter describes these programs, the job folder, the stage list, the 360 video and the package step. The
browser page belongs to the chapter "The browser interface and the demo gallery". Other chapters describe the work
inside the stages, and the stage list below names them. In this chapter, `J` names the job folder and `RUNS` names
the runs folder. `G` names the HARPOR root, and `C` names the repository.

## The parts and where they run

| File | Role | Runs in |
|---|---|---|
| `harpor/webapp/server.py` | the start command, the token gate and every HTTP route | `envs/web`, in the server process |
| `harpor/webapp/__main__.py` | makes `python -m harpor.webapp` call `server.main()` | `envs/web` |
| `harpor/webapp/jobs.py` | job folders, `job.json`, the Runner, the key checks and the package step | `envs/web`, in the server process |
| `harpor/webapp/steps.py` | the stage list, the command of each stage, and the done, skip and guard rules | `envs/web` |
| `harpor/webapp/run.py` | the terminal command | `envs/web` |
| `harpor/webapp/turntable.py` | the 360 video: render, then encode | `envs/sam3d` and `envs/web` |
| `harpor/agent/blender/turntable.py` | the Blender script of the 360 video | Blender 5.2 in the agent's sandbox |

The server process needs only `envs/web`: FastAPI, uvicorn, PyAV, NumPy, Pillow, SciPy and rosbags. The key test
for Claude models also needs the `anthropic` package, version 1.15.0. Every stage runs as one subprocess,
`bash -c SCRIPT`, which calls the interpreter of its own environment by its full path. The server runs on the GPU
machine, from the repository root. On a Slurm cluster, `start_slurm.sh` starts the server inside a GPU job (see the
chapter "Installation, environments and deployment").

## Starting the server

### The command and its flags

```bash
python -m harpor.webapp [--runs DIR] [--host 127.0.0.1] [--port 0] [--demos DIR]
```

| Flag | Default | Meaning |
|---|---|---|
| `--runs DIR` | `WEBAPP_RUNS`, else `$G/webapp_runs` | the runs folder, which holds the job folders |
| `--host` | `127.0.0.1` | the address that the server listens on |
| `--port` | `0` | the port, or `0` for a free port that the system picks |
| `--demos DIR` | `WEBAPP_DEMOS`, else none | a demos folder for `/demos.html`, read and tested once at the start |

`steps.config_from_env()` builds a `Config` from the environment, and the flags replace its fields.

| Config field | Source | Meaning |
|---|---|---|
| `G` | `HARPOR_ROOT`, else `~/harpor` | the root with `envs/`, `sif/` and the model clones |
| `runs` | `WEBAPP_RUNS`, else `G/webapp_runs` | the runs folder |
| `demos` | `WEBAPP_DEMOS`, else none | the demos folder |
| `code` | the repository of the running server | the repository that the stages run from |
| `sandbox` | `HARPOR_SANDBOX`, else none | `docker:IMAGE`, else the stages use `$G/sif/harpor-agent.sif` |

### The start sequence

1. `main` parses the flags and builds the `Config`.
2. `main` opens an IPv4 socket, sets `SO_REUSEADDR` and binds the socket to the host and the port. A bind error
   stops the program with `cannot listen on <host>:<port>: <error>`.
3. `main` reads the bound port and the fully qualified name of the machine (`socket.getfqdn()`). Then it makes a
   new login token with `secrets.token_urlsafe(32)`, which gives about 43 characters.
4. `make_app(cfg, token)` reads the demos folder, creates the Runner and wraps FastAPI in the token gate. A demos
   folder that breaks a rule stops the program with `the demos folder: <reason>`. This test runs before the Runner
   claims the runs folder.
5. `main` installs its own SIGTERM handler.
6. `main` writes `~/.config/harpor/webapp.json`.
7. `main` prints the login details.
8. `main` runs uvicorn on the bound socket, in this one process. The log level is `info`, the access log is off,
   and the graceful shutdown lasts at most 3 s.
9. When uvicorn returns, `main` deletes `webapp.json` if the file still holds this server's token.

The bind comes before the file, so the port is known also for `--port 0`. The printed lines look like this:

```text
HARPOR web app on <node>:<port>, runs in <runs folder>
login details in <home>/.config/harpor/webapp.json
demos: <n> from <demos folder>
on this machine: http://localhost:<port>/?token=<token>
from another computer: ssh -L <port>:<target>:<port> <via>, then open the same URL there
```

The `demos:` line appears only with a demos folder. With `--host 127.0.0.1`, the target is `127.0.0.1` and the
via part is `<this machine>`. With any other host, the target is the node name and the via part is `<login node>`.

### The login file webapp.json

| Key | Content |
|---|---|
| `node` | the fully qualified name of the machine |
| `port` | the bound port |
| `token` | the login token |
| `url_path` | `/?token=<token>` |
| `slurm_job` | `SLURM_JOB_ID`, or null |
| `slurm_node` | `SLURMD_NODENAME`, or null |

`write_info` creates `~/.config/harpor` with mode 0700 when the folder is missing. An existing folder keeps its
mode. The file has mode 0600 and replaces an older file atomically. `start_slurm.sh` reads the file on the login
node, because the home folder is shared with the compute nodes. The script reuses a server only when `slurm_job`
is its job and `slurm_node` is one of the job's nodes. At exit, `remove_info` deletes the file only when its token
is still this server's, because a later start can replace the file meanwhile.

### Host and port rules

The default host `127.0.0.1` accepts connections from the same machine only. The printed `ssh -L` line then forwards a
port of another computer to that machine. `start_slurm.sh` starts the server with `--host 0.0.0.0 --port 0`, because
its alive test calls the server from the login node. `open_slurm.sh` then forwards `localhost:8765` on the laptop to
the node and the port over SSH. On a cluster, the port of a compute node is open to the other users of the cluster.
The token gate is the protection against them.

### Stopping the server

Uvicorn shuts down on SIGTERM and then raises the signal again with the handler that it found. That handler is
`_exit_on_sigterm`, which raises `SystemExit(128 + signal)`. So `main`'s `finally` block runs, deletes
`webapp.json`, and the process ends with code 143. Without this handler, the process would die at the second
signal, and the block would not run.

After Ctrl-C, uvicorn shuts down and raises `KeyboardInterrupt` again, which `main` suppresses. In both cases, the
FastAPI lifespan calls `Runner.shutdown` when the app stops. So no stage keeps the GPU after the server stops.

## The token gate

`TokenGate` is an Asynchronous Server Gateway Interface (ASGI) middleware in front of FastAPI. It treats each
request in this order:

1. A scope that is not HTTP, such as the lifespan, passes to the app.
2. `GET /?token=T` with the right token gets a 303 redirect to `/`. The answer sets the cookie `harpor_webapp`
   to the token, with `HttpOnly` and `SameSite=Strict`. The redirect takes the token out of the address bar.
3. A request whose `harpor_webapp` cookie holds the token passes.
4. `GET /help.html` and `GET /static/style.css` pass without the cookie. They hold no job data, and the help page
   explains how to log in.
5. Every other request gets 401 with the text `open the URL with ?token= that the server printed`.

The comparison uses `secrets.compare_digest`. An empty token or cookie never passes. The cookie has no expiry time
and no `Secure` attribute, and the server speaks plain HTTP. A new server start makes a new token, so the cookie of
an earlier start no longer passes. The gate covers static files too, and also `HEAD` and `POST` requests to the help
page.

## The job folder

### The job id and the folder

Each job lives in `RUNS/<job_id>/`. The **job id** has the form `YYYYmmdd-HHMMSS-<6 hex>`: the local time of the
upload and three random bytes. The pattern `jobs.ID` is `\d{8}-\d{6}-[0-9a-f]{6}`. The Runner accepts a job id only
when it matches this pattern and the folder holds `job.json`. So a path such as `../x` never names a job, and the
routes answer 404 `no such job`. The jobs list sorts the ids in reverse order, which puts the newest job first.

`create_job` makes the folder with mode 0700 and then sets that mode again with `os.chmod`. It makes `J/video` and
`J/logs` with mode 0700 and writes `J/job.json` with mode 0600. The upload goes to `J/video/<name>`.

### Input kinds and the saved name

| Kind | Suffixes | Note |
|---|---|---|
| `video` | `.mp4 .mov .m4v .avi .mkv .webm` | a phone video |
| `rosbag` | `.bag .mcap .db3` | a ROS 1 bag, or a ROS 2 bag in MCAP or SQLite form |
| `stray` | `.zip` | a zipped Stray Scanner export, with LiDAR on by default |

ROS is the Robot Operating System. `jobs.kind` compares the suffix in lower case. The upload route classifies the
saved name, not the name that the browser sent.

`jobs.safe_name` keeps the last part of the path. It replaces each run of characters other than ASCII letters,
digits, `_`, `.` and `-` with `_`. It strips leading dots from the stem and uses `video` for an empty stem. The
suffix stays, so `..bag` becomes `video.bag`, which is still a rosbag. For example, `../../My clip (1).MOV` becomes
`My_clip_1_.MOV`.

### job.json

`job.json` holds the whole state of a job. It never holds an API key.

| Key | Initial value | Meaning |
|---|---|---|
| `id` | the job id | the folder name |
| `created` | local time, `YYYY-mm-ddTHH:MM:SS` | when the folder was made |
| `video` | `{name, path, bytes: null}` | the saved name, its absolute path, and its size after the upload |
| `source` | `{kind, topic: null}` | the input kind, and a bag's camera topic |
| `agent` | `astra` | `astra`, `opus`, `fable` or `none` |
| `status` | `uploaded` | the job status |
| `mode` | `auto` | `auto` or `manual` choice of views |
| `prompt` | null | the object noun |
| `slug` | null | the noun in lower case with `_`, from `sam3_masks.slug` |
| `n_views` | 6 | the number of views in auto mode |
| `picks` | `[]` | the frames that the user picked in manual mode |
| `view0` | null | the frame of view 0, or a pool name after a review |
| `auto_continue` | false | true: no stop after `select` |
| `overrides` | `{locked: [], excluded: [], instance: {}}` | the choices of the view review |
| `articulated` | false | true: an object with moving parts |
| `parts` | `{mode: vlm, list: [], confirmed: false}` | who lists the parts, the list, and its confirmation |
| `effort` | null | the effort level of the job's model, or null for each model's default |
| `lidar` | null, or `{kind: stray}` for a Stray job | the source of the metric scale |
| `calibration` | null | the uploaded LiDAR-camera calibration |
| `turntable` | false | true: render the 360 video |
| `lidar_geometry` | `inspect` | `off`, `inspect` or `sculpt` |
| `undistort` | false | true: the `extract` stage writes pinhole frames |
| `stages` | a pending record for each stage | the stage records |
| `current` | null | the stage that runs now |
| `error` | null | why the job failed |
| `warnings` | `[]` | warnings for the user |
| `key_ok` | false | true while the Runner holds a key for the job's agent |

The `agent` key names the job's model. `astra` is GPT-6.2-Astra in the Codex command-line tool, with an OpenAI key.
`opus` and `fable` are Claude Opus 5.5 and Claude Fable 5.2, with an Anthropic key. `none` turns the agent off.
`parts` gets `split: false` when the job skips the split of the mesh. A job without that key splits.

A `lidar` value of `{kind: rosbag, topic: T}` names a light detection and ranging (LiDAR) topic of the bag. The
`calibration` record holds `name`, `bytes`, `sha256` and `lidar_topic`. It also holds the fields that
`lidar_scale.read_calibration` parsed: `T_cam_lidar`, `camera_axes`, `time_offset_s`, `K`, `D`, `distortion_model`
and `image_size` (see the chapter "Metric scale from LiDAR"). The app never writes the key `ignore_low_iou`. A
person can add it by hand, and `true` lets the agent run on a poor Stage A mesh.

### The stage record

| Key | Meaning |
|---|---|
| `status` | `pending`, `running`, `done`, `skipped` or `failed` |
| `started` | the start time as Unix time in seconds, or null |
| `ended` | the end time, or null |
| `returncode` | the exit code of the stage process, or null |
| `note` | a short reason: a skip reason, a failure reason or `cancelled` |

A new record is `{status: pending, started: null, ended: null, returncode: null, note: null}` (`steps.STAGE`). A
cancelled stage has the status `failed` and the note `cancelled`.

### Job statuses

| Status | Meaning |
|---|---|
| `uploaded` | the folder exists, and the upload runs |
| `analyzing` | the `topics` and `frames` stages run |
| `choose_topic` | a bag with several camera topics waits for the user's choice |
| `ready` | the input is analyzed, and the job waits for Start |
| `queued` | the build waits for the worker |
| `running` | the worker runs the build |
| `review` | the job waits for the user |
| `done` | every stage is done or skipped |
| `failed` | a stage failed, the Runner hit an error, or the server stopped |
| `cancelled` | the user cancelled the job |

A job in `analyzing`, `queued` or `running` is **busy** (`jobs.ACTIVE`). A busy job refuses a delete, a Start, a
change of topic or calibration, and every run. The jobs list shows `uploading` while an upload runs, but
`job.json` never stores that status.

### Atomic saves and the lock

`fileio.write_json` writes a temporary file `.<name>.<12 hex>` in the same folder and then calls `os.replace`. The
temporary file is created exclusively, with mode 0600 for a private file. Readers never see a partial file.
`job.json` is private and uses an indent of 1.

`jobs.update` and `jobs.update_stage` read, change and save `job.json` under one module-wide reentrant lock. The
Runner's condition variable uses the same lock. So the threads of the server and of the Runner never mix two
read-modify-write cycles.

Other files follow the same pattern. The upload goes to `<name>.part` first. The calibration goes to
`.tmp_<name>`, the package step writes `.results.zip.tmp`, and the encode writes `.tmp_turntable.mp4`.

### What a rerun deletes

Before a stage runs again, `jobs._clear` deletes the outputs that `jobs.DERIVED` lists for it. The other stages
replace their own files.

| Stage | Deleted paths |
|---|---|
| `frames` | `frames/meta.json`, `frames/thumbs`, `frames/stamps.json`, `frames/preview.mp4`, `frames/.tmp_preview.mp4` |
| `extract` | `frames/pool.json`, `frames/undistort.json`, `scene`, `pool` |
| `lidar` | `pool/lidar.json`, `lidar/check`, `lidar/cloud` |
| `select` | `selection.json`, `run` |
| `vomp` | `run/vomp` |
| `propose` | `run/proposal.json` |
| `parts` | `run/parts`, `run/parts.glb`, `run/parts.json` |
| `agent` | `agent` |
| `align` | `physics` |
| `estimate` | `physics/estimate_views.jpg` |
| `turntable` | `turntable` |
| `package` | `results.zip` |

A clear of `extract` deletes all of `scene` and `pool`, so the outputs of `masks`, `prep` and `da3` go too. A clear
of `select` deletes all of `run`. The LiDAR samples cache (`lidar/samples.*` and `lidar/clouds.npz`) and the
uploaded calibration stay. A symbolic link at a listed path is unlinked, never followed.

### Older job folders

`steps.job` reads `job.json`. A job made while the parts stages were out of the code has no record of `propose` and
`parts`. These two read as pending, and nothing is written back. Any other missing record makes `jobs.progress` and
`jobs.update_stage` raise `KeyError`. The README says that folders of older versions are not supported from
2026-11-21 on.

## The Runner

One **Runner** runs the jobs of one runs folder. The server makes it in `make_app`, and the terminal command makes
its own.

### The holder of a runs folder

The Runner writes `RUNS/.runner.json` with mode 0600. The file holds `pid`, `host`, `slurm_job`, `started` and
`id`, a random 16-hex identifier. Before it writes the file, the Runner reads the old one. When the old file names
another process and `holder_alive` says that this process runs, the Runner stops with this message:

```text
another HARPOR server runs the jobs in <RUNS> (pid <p> on <host>, Slurm job <j>); stop it
first, or delete <RUNS>/.runner.json if it is gone
```

A Runner of the same process takes over, as a restart in the tests does. `holder_alive` decides with these rules:

- On the same host, the process id must be a positive whole number. `os.kill(pid, 0)` must succeed, so the process
  exists and belongs to this user.
- The command line of that process must name `harpor.webapp` or `harpor/webapp`. The Runner reads
  `/proc/<pid>/cmdline`, or `ps -o command=` with a 5 s timeout. A command line that cannot be read counts as a
  server.
- On another host, `slurm_job` must be a string of ASCII digits. `squeue -h -j <job> -o %T` must answer within 20 s
  with `RUNNING`, `COMPLETING`, `CONFIGURING`, `SUSPENDED`, `STOPPED` or `SIGNALING`.
- When Slurm gives no answer, the Runner prints that it takes the runs folder. A file that cannot be read or parsed
  counts as gone.

The holder file guards against a second server that a person starts by mistake. The code comment adds that the file
is not a lock against two servers that start in the same second. Two Runners on one folder would fail each other's
jobs and run two GPU stages at once.

### Start-up and the recovery after a crash

The Runner starts in this order:

1. It makes the runs folder.
2. It claims the folder (`.runner.json`).
3. It makes the key folder with mode 0700. The folder must be a real folder of this user, else the Runner stops with
   `<folder> is not a folder of this user; remove it`.
4. It deletes every `*.env` file in the key folder. A server that died can leave such files.
5. It recovers the jobs of an earlier server.
6. It starts the worker thread.

The recovery reads every `RUNS/*/job.json`. It sets `key_ok` to false, because no Runner holds a key after a
start. The recovery skips a `job.json` that it cannot read.

For a busy job, each running stage gets the status `failed`, the note `the server stopped`, and an end time. The end
time is the last change of the stage log, because the stage ended about then. The job gets the status `failed` and
the error `the server stopped while this job ran; resume it`. A queued job without a running stage fails in the same
way.

### The upload and the analysis

`Runner.new_upload` creates the job folder and marks the job as uploading. An uploading job is busy: it refuses a
delete and every stage. `Runner.upload_done(job_id, n)` ends the upload. With `n` bytes, it stores the size in
`video.bytes` and starts the analysis. With `None`, it deletes the job folder, so a failed upload leaves no job.

`Runner.submit_analyze(job_id, topic=None)` starts the analysis in a new thread of its own. The analysis needs no
GPU, so it starts at once, also while another job builds. The method works in these steps:

1. The job must be idle.
2. With a topic, the job must be a rosbag job, and it must not be in `review` or `done`.
3. With a topic, the method deletes the outputs and records of every build stage. It sets `source.topic`, clears
   the picks, view 0 and the overrides, and deletes a calibration that was made for another camera topic.
4. The method deletes the outputs of `frames` and resets its record. It resets the `topics` record unless that stage
   is done with its output.
5. The job becomes `analyzing`, with no current stage, no error and no warnings.

The thread runs `topics` unless its record says done, and stops when `topics` neither finishes nor skips. Then it
decides whether `frames` can run. When `frames` finishes, the job becomes `ready`.

The `frames` stage of a video or a Stray Scanner capture always runs. A bag needs a topic that is one of the camera
topics in `frames/topics.json`. A bag with exactly one camera topic takes that topic. A bag with several waits in
`choose_topic`.

### The build queue and the worker

The queue holds entries `(job_id, first stage, pause)`. One worker thread takes them in order and builds one job at
a time, because the machine has one GPU. Other jobs wait as `queued`. The GPU flag of a stage (`steps.GPU`) only
informs the page. The Runner treats every build stage in the same way.

`Runner._build` runs a build in these steps:

1. The job becomes `running`, unless it was cancelled meanwhile.
2. For each stage from the first stage to `package`, the Runner skips the stage when its record says done and
   `steps.done` finds its outputs. Else it runs the stage.
3. A stage that ends other than done, skipped or warned ends the build.
4. After `select`, the build stops in `review` when `select` ran and the entry asks for a pause.
5. After `propose`, the build stops in `review` while the part list waits for the user (`steps.pause_after`).
6. After the last stage, the job becomes `done`.

An error in the Runner's own code does not stop the queue. The current stage then gets the status `failed` with the
note `runner error: <error>`. The job gets the same text as its error.

### How one stage runs

`Runner._run_stage` runs one stage and records it. It returns `done`, `skipped`, `warned`, `failed`, `review` or
`cancelled`.

1. When `steps.skip` gives a reason, the record becomes `skipped` with that reason as its note.
2. Before `propose` runs, the Runner sets `parts.confirmed` to false, because a new proposal is not confirmed.
3. For a stage that takes the API key (`steps.needs_key`), the Runner looks for a key held for the job's agent.
   Without one, the stage note says `waiting for the <provider> API key`. The job stops in `review` with the
   warning `jobs.NO_KEY`. With a key, the Runner writes the key file.
4. The Runner appends the line `== <stage> <YYYY-mm-dd HH:MM:SS>` to `J/logs/<stage>.log`.
5. Under the lock, the Runner stops here when the job was cancelled meanwhile. Else the record becomes `running`
   with its start time, and `job.json` names the stage as `current`.
6. The Runner starts the stage process and waits for it.
7. The Runner forgets the process and deletes the key file, also after an error.
8. A cancelled job records the stage as `failed` with the note `cancelled`, and the job becomes `cancelled`.
9. Exit code 0, no guard reason and `steps.done` true make the record `done`.
10. `select` with exit code 2 and a `selection.json` means that the automatic selection needs help. The record says
    so, and the job stops in `review` with the selection's warnings. The last warning is
    `Pick the frames by hand, or lock or exclude views and select again.`
11. Else the stage failed. Its note is the guard reason, or `exit <code>: <last line>`, or
    `it finished without writing its output` after exit code 0.
12. A failed optional stage adds the warning `<label>: <reason>` and returns `warned`, and the build goes on.
13. Any other failed stage makes the job `failed` with the error `<stage>: <reason>`.

The last line is the last line of the newest run in the log, without `PROGRESS` lines. The Runner reads at most the
last 8,192 bytes and cuts the line to 300 characters. The only optional stage is `turntable`, with the label
`360 video` (`steps.OPTIONAL`).

### The stage process and its environment

`steps.command(stage, job, cfg, key_file)` returns the command line, the working folder and the environment
additions. The Runner starts the process with these settings:

- The command line is `["bash", "-c", SCRIPT]`.
- The working folder is the repository (`Config.code`).
- The environment is the server's environment plus `PYTHONUNBUFFERED=1`, so that `PROGRESS` lines reach the log at
  once.
- Standard input is `/dev/null`. Standard output and standard error go to the stage log.
- `start_new_session=True` puts the process in a new session and a new process group. The group id is the
  process id.

Every script starts with the same four lines:

```bash
set -eo pipefail
G=<HARPOR root>
J=<RUNS>/<job id>
C=<repository>
```

The environment lines come from the cluster run scripts of Stage A and of VoMP, with two differences.
`OMP_NUM_THREADS` is 16 unless the server's environment sets it. No stage sets `TORCH_CUDA_ARCH_LIST`, because
nvdiffrast clears it and builds its plugin for the visible GPUs.

| Name | Exported value |
|---|---|
| `STAGE_A_ENV` | `HF_HOME`, `TORCH_HOME`, `TORCH_EXTENSIONS_DIR` under `$G/.cache`, `OMP_NUM_THREADS`, `CONDA_PREFIX`, `CPATH`, `LIBRARY_PATH` and `PATH` of `$G/envs/sam3d` |
| `SAM3_ENV` | `HF_HOME=$G/.cache/huggingface` |
| `VOMP_ACTIVATE` | the micromamba shell hook of `$G/tools/micromamba`, then `micromamba activate $G/envs/vomp11` |
| `VOMP_ENV` | `CUDA_HOME=$CONDA_PREFIX`, `HF_HOME`, `TORCH_HOME`, `TORCH_EXTENSIONS_DIR=$G/.cache/torch_extensions_vomp11`, `OMP_NUM_THREADS`, `CPATH`, `LIBRARY_PATH` |
| `MUJOCO_ENV` | `HARPOR_MUJOCO=$G/envs/mujoco/bin/python` |

The agent's sandbox also runs Blender. It is `--sif $G/sif/harpor-agent.sif`, an Apptainer image in the
Singularity Image Format (SIF), or `--sif docker:IMAGE` from `HARPOR_SANDBOX`. Only the path of the key file goes on
a command line, never the key.

### Logs and progress

Each stage appends to `J/logs/<stage>.log`, so a log keeps every run of its stage. A header line `== <stage> <time>`
starts each run. A stage reports its progress with lines `PROGRESS x`, where x is a fraction from 0 to 1.
`jobs.last_progress` reads the last 65,536 bytes of the log and keeps the newest run. It takes the last line that
matches `PROGRESS <number>` and clamps the number to [0, 1].

`jobs.progress(J)` gives one record for each stage, in stage order. The record adds `name`, `gpu`, `seconds` and
`progress` to the stage record. `seconds` is the end time, or now, minus the start time, rounded to 0.1 s. `progress`
is set only for a running stage. The page, the event stream and the terminal command all read these records.

### Skip, guard and done

`steps.skip(stage, J)` gives the reason to skip a stage, else nothing.

| Stage | Skip reason |
|---|---|
| `topics` | `video input` for a video, `Stray Scanner capture` for a Stray capture |
| `lidar` | `turned off: no LiDAR` |
| `propose`, `parts` | `turned off: rigid object` |
| `agent` | no agent: `turned off: physics uses the Stage A mesh`, or for an articulated job, a note that its parts get no joints and the job makes no physics files |
| `agent` | mean mask intersection over union (IoU) below 0.5 without `ignore_low_iou`: the IoU and the GLB that physics uses |
| `estimate`, `mjcf`, `usd`, `urdf` | no agent: `turned off: the friction needs the job's model and API key` |
| `turntable` | `turned off` when the job did not ask for the 360 video |

The IoU comes from `run/placement.json` `check.mean_mask_iou`. A poor placement skips only the agent stage. The
estimate stage still takes the key and gives the friction.

`steps.guard(stage, J)` gives a reason that makes a stage fail even with exit code 0:

- `lidar`: `pool/lidar.json` says `ok` is not true. The reason is `LiDAR scale: <reason>`.
- `topics`: `frames/topics.json` lists no camera topic. The reason names the unusable topics.
- `masks`: fewer than 2 frames have a mask. The reason is `SAM 3 found <noun> in only <k> frames; try another noun`.

`steps.done(stage, J)` decides whether the outputs of a stage are all there. A JSON file that does not parse counts
as missing. The next section lists the rule of each stage.

### Cancel and the process groups

`Runner.cancel(job_id)` returns at once. It acts only on a busy job or a job in `review`:

1. It records the time of the cancel and drops the key held for the job.
2. It removes the job's entries from the queue.
3. Without a running process, the job becomes `cancelled` at once.
4. With a running process, it sends SIGTERM to the process group of the stage.

`Runner._wait` polls the stage every 0.2 s. The process group of a cancelled stage has `kill_after_s` (10 s) from the
cancel to end, and then gets SIGKILL. The Runner waits for the whole group, not only for bash, because the agent
stage needs time to stop its container. After a stage ends without a cancel, the Runner sends SIGKILL to the group at
once, so no child process stays. A test shows that a stage that ignores SIGTERM dies between 1.9 s and 6 s after a
cancel with `kill_after_s` set to 2 s.

### Submit and resume

`Runner.submit_build(job_id, api_key, checked_calibration, **settings)` queues a new build from `extract`:

1. The job must be idle, and its `frames` stage must be done.
2. The Runner adds the settings to the job and makes the slug of the noun.
3. `jobs.parts_settings` puts `articulated` and `parts` in the form that the build runs with.
4. The Runner validates the effort level.
5. With LiDAR, a calibration whose SHA-256 hash differs from the one that the server tested is refused:
   `the calibration changed while the job was starting; press Start again`.
6. `jobs.lidar_settings` tests the LiDAR setting without opening the bag.
7. With an agent and a key, the Runner holds the key. Else it drops any key held for the job.
8. The Runner deletes the outputs of every build stage, resets their records and queues
   `(job, extract, not auto_continue)`.

`Runner.resume(job_id, from_stage, api_key, confirm_parts, parts_list, checked_calibration, **fields)` queues a run
from a later point. The fields can set `overrides`, `view0`, `agent` and `lidar_geometry`. The method applies these
rules in order:

1. A confirmation of the part list always starts from `parts`. A part list without a confirmation is an error.
2. The start must be a build stage, from `extract` to `package`, and the job must be idle.
3. A confirmation needs a job that waits for its part list. A waiting job without a confirmation cannot start after
   `propose`.
4. A job that was cancelled or failed while its part list waited starts from `propose`, so it stops at the list
   again.
5. A calibration that changed after the server's test is refused:
   `the calibration changed while the run was starting; try again`.
6. With `undistort`, frames that are not current move a start after `extract` back to `extract`. With LiDAR, a
   scale that is not done moves a start after `lidar` back to `lidar`. A confirmation in either case is refused,
   because those runs would drop the list.
7. A confirmation without a list takes the VLM's list from `run/proposal.json`. The list must pass
   `harpor.parts.propose.validate`.
8. An articulated job in mode `user` without a list is refused when the run would reach `propose`.
9. A start after `align` moves to `align` when the outputs of `align` are missing, because every later stage reads
   them.
10. A start after `vomp` moves to `vomp` when the run runs `align`, or the agent changed, and VoMP's output is
    missing.
11. A start at or before `select` deletes the outputs from the start on and resets those records. The `da3` record
    stays, unless the run starts at `da3`. The job stops in `review` again when it was in review or when
    `auto_continue` is off.
12. A start after `select` needs a done `select` with its outputs, else `the views are not selected yet`. An optional
    stage that the caller named runs again with every stage after it.
13. A confirmation writes the confirmed list with `propose.confirm`. It deletes the outputs from `parts` on and sets
    `parts.list` and `parts.confirmed` in `job.json`.
14. Another agent or LiDAR geometry mode, with a start after `select`, reruns `agent` and every stage after it.
15. A given key replaces the held key. Another agent without a key drops the held key.
16. The job becomes `queued` with no error and no warnings. The method queues the run and returns its first stage.

The DA3 output stays across mask changes. `steps.done("da3")` is false when `prep` makes a view that is not in that
output, so `da3` runs again only then. A change of the LiDAR geometry mode alone keeps the key, but a change of agent
drops it.

### Shutdown

`Runner.shutdown` runs when the server stops. It empties the queue and cancels every job with a running stage. It
waits up to 15 s (`kill_after_s` plus 5 s) for the stages to end. Then it deletes every `*.env` file in the key
folder. It deletes `.runner.json` only when the file still holds this Runner's identifier. A queued job keeps the
status `queued` and fails at the next start, in the recovery.

## The stages in order

`steps.NAMES` lists 21 stages. `topics` and `frames` form the analysis. The other 19, from `extract` to `package`,
form the build (`jobs.BUILD`).

| Stage | Environment | GPU | Done when | Skipped when |
|---|---|---|---|---|
| `topics` | `envs/web` | no | `frames/topics.json` exists | video or Stray input |
| `frames` | `envs/web` | no | `frames/meta.json` exists | never |
| `extract` | `envs/web` | no | every pool frame has a PNG in `scene/images` | never |
| `masks` | `envs/sam3seg` | yes | `scene/sam3_<slug>/sam3.json` exists | never |
| `prep` | `envs/sam3d` | no | `pool/prep.json` exists | never |
| `da3` | `envs/da3` | yes | `pool/da3_output.npz` covers every pool view | never |
| `lidar` | `envs/web` | no | `pool/lidar.json` is ok and current | no LiDAR |
| `select` | `envs/web` | no | `selection.json` is ok and `run/da3_output.npz` exists | never |
| `sam3d` | `envs/sam3d` | yes | `run/pose.json` exists | never |
| `vomp` | `envs/vomp11` | yes | `run/vomp/summary.json` exists | never |
| `place` | `envs/sam3d` | no | `run/placement.json` exists | never |
| `propose` | `envs/sam3d` | no | `run/proposal.json` exists | rigid object |
| `parts` | `envs/sam3seg`, `envs/sam3d` | yes | `run/parts.json` exists | rigid object |
| `agent` | `envs/sam3d` | yes | `agent/result.json` exists | no agent, or a poor placement |
| `align` | `envs/sam3d` | no | `physics/aligned.json` and `physics/summary.json` exist | never |
| `estimate` | `envs/sam3d` | no | `physics/summary.json` has `estimate`, and `physics/estimate_views.jpg` exists | no agent |
| `mjcf` | `envs/mujoco` | no | `physics/mjcf/mjcf.json` has `compiled` | no agent |
| `usd` | `envs/mujoco` | no | `physics/usd/usd.json` has `checked` | no agent |
| `urdf` | `envs/mujoco` | no | `physics/urdf/urdf.json` has `checked` | no agent |
| `turntable` | `envs/sam3d`, `envs/web` | yes | `turntable/turntable.json` exists | not asked for |
| `package` | `envs/web` | no | `results.zip` exists | never |

Each stage below gives its command, its inputs and outputs, and the questions that it asks. A command line is
shortened: `py(ENV)` stands for `$G/envs/ENV/bin/python`, and every Python call starts with `cd $C &&`.

### topics

- Command: `py(web) -m harpor.webapp.video topics --job "$J"`.
- Input: the uploaded bag. Output: `frames/topics.json` with the camera topics, the unusable topics, the LiDAR
  topics and the unusable LiDAR topics, and preview images in `frames/topic_previews/`.
- Failure: the guard fails a bag without a camera image topic.
- Question: the camera topic, when the bag has more than one. The job then waits in `choose_topic`.
- Work: see the chapter "Inputs: video, rosbag and Stray Scanner".

### frames

- Command: `py(web) -m harpor.webapp.video analyze --job "$J"`.
- Input: the video, the bag topic, or the Stray zip, which the stage first unpacks into `video/stray/`.
- Output: `frames/meta.json`, the thumbnails in `frames/thumbs/`, the preview video `frames/preview.mp4`, and
  `frames/stamps.json` for a bag.
- Question: after this stage, the job waits in `ready` for the Start form.
- Work: see the chapter "Inputs: video, rosbag and Stray Scanner".

### extract

- Command: `py(web) -m harpor.webapp.video extract --job "$J"`.
- Output: `frames/pool.json` and one PNG of every pool frame in `scene/images/`. With `undistort`, the stage writes
  pinhole frames and `frames/undistort.json`.
- Done rule: every name in `frames/pool.json` has its PNG. With `undistort`, `frames/undistort.json` must also
  have version 1 (`UNDISTORT_VERSION`) and the SHA-256 hash of the job's current calibration.
- Work: see the chapter "Inputs: video, rosbag and Stray Scanner".

### masks

- Command: `export HF_HOME=...`, then `rm -f "$J/scene/sam3_<slug>/sam3.json"`, then
  `py(sam3seg) -m harpor.stage_a.sam3_masks --scene "$J/scene" --prompt=NOUN`, with `--pick NAME=K` for each instance
  override.
- The `rm` removes the old marker, so a failed run never looks done. The noun is one word after `--prompt=`, so a
  noun such as `-cup` is not read as an option.
- Output: `scene/sam3_<slug>/sam3.json` and check images in `scene/sam3_<slug>/check/`.
- Work: Segment Anything Model 3 (SAM 3) masks every pool frame (see the chapter "Stage A: masks, views, depth,
  MV-SAM3D and placement").

### prep and da3

- `prep` first removes `pool/input`, `pool/masks` and `pool/prep.json`, so that a view that lost its mask does not
  stay in the pool. Then it runs `py(sam3d) -m harpor.stage_a.mvsam3d prep` with `--scene "$J/scene"`,
  `--mask-prompt sam3_<slug>` and `--out "$J/pool"`.
- `da3`: `$G/envs/da3/bin/python -m harpor.stage_a.mvsam3d da3 --da3-root $G/Depth-Anything-3 --out "$J/pool"`.
  Depth Anything 3 (DA3) writes `pool/da3_output.npz`.
- Both export `STAGE_A_ENV`. Work: see the chapter "Stage A: masks, views, depth, MV-SAM3D and placement".

### lidar

- Command: `py(web) -m harpor.webapp.lidar scale --job "$J"`.
- Output: `pool/lidar.json`, check images `lidar/check/<view>.jpg`, the points of each view `lidar/cloud/<view>.glb`
  and the samples cache.
- Done rule: `ok` must be true. The record's version must equal `lidar_scale.VERSIONS` of the job's LiDAR source,
  which is 3 for a bag and 2 for a Stray capture. The record's calibration hash must equal the job's.
- An upload or a delete of the calibration, or a newer estimator, makes the scale stale. The next Build or retry then
  starts from `lidar`. That run stops in review when the job was in review or `auto_continue` is off.
- Work: see the chapter "Metric scale from LiDAR".

### select

- Command: `py(web) -m harpor.webapp.views select --job "$J"`.
- Output: `selection.json` and the run folder `run/`, with `run/da3_output.npz` and `run/lidar/<i>.glb`.
- Exit code 2 with a `selection.json` sends the job to `review`, because the automatic selection needs help.
- Question: the job stops for the view review unless `auto_continue` is true.
- Work: see the chapter "Stage A: masks, views, depth, MV-SAM3D and placement".

### sam3d, vomp and place

- `sam3d`:
  `py(sam3d) -m harpor.stage_a.mvsam3d sam3d --mv-root $G/MV-SAM3D --sam3d-root $G/sam-3d-objects --out "$J/run"`.
  Output: `run/pose.json` and `run/canonical.glb`.
- `vomp`: `rm -rf "$J/run/vomp"`, then the micromamba activation of `envs/vomp11`, then
  `cd $G/VoMP && python $C/harpor/physics/vomp_run.py --glb "$J/run/canonical.glb" --out "$J/run/vomp" --opaque-input`.
  VoMP runs on the first generated mesh, before placement and agent edits.
- `place`: `py(sam3d) -m harpor.stage_a.mvsam3d place --out "$J/run"`. Output: `run/placement.json`,
  `run/posed.glb` and the overlays `run/overlay_<i>.png`.
- Work: see the chapters "Stage A: masks, views, depth, MV-SAM3D and placement" and "Physical properties and
  simulation models".

### propose and parts

- `propose`: `py(sam3d) -m harpor.parts.stage propose --job "$J"`. In the modes `vlm` and `vlm_edit`, the stage
  takes the key file: `--key-file F --agent A`, and `--effort E` when the job sets an effort.
- `propose` output: `run/proposal.json`. Question: in mode `vlm_edit`, the job stops for the part list, whatever
  `auto_continue` says.
- `parts`: `rm -f "$J/run/parts.json" "$J/run/parts.glb"`. Then
  `py(sam3seg) -m harpor.stage_a.part_masks --run "$J/run" --proposal "$J/run/proposal.json" --out "$J/run/parts/sam3"`.
- Then, in `envs/sam3d`: `harpor.parts.stage vote`, `split` with `--sif` (Blender in the sandbox) and `finish`.
  `finish` writes `run/parts.json` last, and the stage also writes `run/parts.glb` and `run/parts/`.
- A job with `split: false` runs `harpor.parts.stage whole` in place of the part masks and the vote.
- Work: a vision-language model (VLM) lists the parts (see the chapter "Articulated objects").

### agent

- Command:
  `py(sam3d) -m harpor.webapp.agent_step --job "$J" --sif SIF --key-file F --agent A [--effort E] --lidar-geometry M`.
- An articulated job also exports `HARPOR_MUJOCO=$G/envs/mujoco/bin/python`, because the host check of a joint runs
  MuJoCo.
- Output: `agent/result.json`, the session folder `agent/s/` and, for a session in rounds, `agent/evidence.json`.
- Work: see the chapters "Stage B: the agent session" and "Articulated objects".

### align, estimate, mjcf, usd and urdf

- `align`: `py(sam3d) -m harpor.webapp.physics_auto align --job "$J"`. Output: `physics/aligned.glb`,
  `physics/aligned.json`, `physics/up.json` and `physics/summary.json`.
- `estimate`: `py(sam3d) -m harpor.webapp.estimate_step --job "$J" --key-file F --agent A [--effort E]`. Output: the
  `estimate` entry in `physics/summary.json`, and `physics/estimate_views.jpg`.
- `mjcf`: `rm -rf "$J/physics/mjcf"`, then
  `py(mujoco) -m harpor.physics.mjcf --glb "$J/physics/aligned.glb" --summary "$J/physics/summary.json" --name NAME --out "$J/physics/mjcf"`.
- `usd` and `urdf`: the same call with `harpor.physics.usd` or `harpor.physics.urdf`, plus `--mjcf "$J/physics/mjcf"`
  and `--out "$J/physics/<stage>"`.
- `NAME` is `physics_auto.sim_name` of the noun: lower case, only `a-z`, `0-9` and `_`.
- Work: see the chapter "Physical properties and simulation models". That chapter describes the MuJoCo XML model
  format (MJCF), the Universal Scene Description (USD) and the Unified Robot Description Format (URDF).

### turntable and package

- `turntable`: `rm -rf "$J/turntable"`, `export STAGE_A_ENV`, then
  `py(sam3d) -m harpor.webapp.turntable render --job "$J" --sif SIF`, then
  `py(web) -m harpor.webapp.turntable encode --job "$J"`.
- `package`: `py(web) -m harpor.webapp.jobs package --job "$J"`. Output: `results.zip`.
- The sections on the 360 video and on the package step below describe both.

## Stops that wait for the user

| Stop | Status | Answer from the page | Answer from the terminal |
|---|---|---|---|
| several camera topics | `choose_topic` | `POST /topic` | `--camera-topic T` |
| the input is analyzed | `ready` | `POST /start` | `--prompt NOUN` and settings |
| the view review after `select` | `review` | `POST /overrides`, or `POST /continue` | `--resume ID`, with `--lock`, `--exclude`, `--view0` or `--instance` |
| the automatic selection needs help | `review` | `POST /overrides`, or a new Start | `--resume ID` with a view answer |
| the part list of mode `vlm_edit` | `review` | `POST /parts`, or `POST /continue` without `from` | `--resume ID`, or with `--parts F` |
| no API key held | `review` | `POST /continue` with `api_key` | `--resume ID` reads the key file again |
| a failed or cancelled job | `failed`, `cancelled` | `POST /continue` with `from` | `--resume ID` |

A job in `review` accepts a new Start too, because it is not busy. `POST /cancel` also ends a job in `review`.

## API keys

### Where a key lives

The page sends the key in the body of `start`, `overrides`, `parts` and `continue`. The server tests the key with
`check_key` before anything runs. Then the Runner keeps it in memory as `(agent, key)` for each job. Only a stage
that takes the key gets it on disk, and only while that stage runs:

- The file is `<key folder>/<job_id>.env`, with the single line `OPENAI_API_KEY=<key>` for astra or
  `ANTHROPIC_API_KEY=<key>` for opus and fable.
- The file has mode 0600 in a folder of mode 0700. The Runner creates it exclusively and deletes it when the stage
  ends.
- The key folder is `/dev/shm/harpor-webapp-<uid>`, or the system temporary folder where `/dev/shm` is missing, as
  on macOS.

The stages that take the key (`steps.needs_key`) are `agent` and `estimate` (`steps.KEYED`). `propose` also takes
it when the job is articulated and a VLM lists the parts. A job without an agent has no stage that takes a key.

The Runner drops the key when the job is done, cancelled or deleted. It also drops the key at a Start without a key,
and at a resume that changes the agent without a new key. A failed build keeps the key for its retry. A server
restart loses every key.

All servers of one user on one machine share the default key folder. Each Runner deletes every `*.env` file in that
folder when it starts and when it stops. For that reason, the terminal command uses a key folder of its own.

### Why job.json never holds a key

`GET /api/jobs/{id}` sends the whole `job.json` to the browser. A key in `job.json` would reach every reader of the
job. The file also stays in the runs folder after the job ends. So `job.json` holds only `key_ok`, which says whether
the Runner holds a key for the job's agent. The logs, the command lines and the error messages never hold the key
either.

### Testing a key

`jobs.check_key(key, agent)` gives `(ok, message)`. The message never holds the key.

1. The key must be a string of 1 to 512 letters, digits, `-` and `_` (`jobs.KEY`). Else the message is
   `an API key is one word of letters, digits, - and _`. The rule keeps the key on one line of the key file.
2. `key_kind_error` tests the prefix before any request. An Anthropic key starts with `sk-ant-`. An OpenAI key
   starts with `sk-` and not with `sk-ant-`. So a key pasted under the wrong agent never goes to the other company.
3. `ask_provider` asks the provider.

For astra, `ask_provider` sends `GET https://api.openai.com/v1/models` with the key, with a timeout of 10 s. For opus
and fable, `check_anthropic_key` asks for the model record of `claude-opus-5-5` or `claude-fable-5-2`. It uses the
`anthropic` package with one retry and a timeout of 20 s.

| Result | Message |
|---|---|
| OpenAI accepts | `OpenAI accepted the key` |
| OpenAI answers an error | `OpenAI rejected the key (HTTP <code>)`, without the body, which quotes part of the key |
| no connection to OpenAI | `could not reach api.openai.com: <reason>` |
| Anthropic accepts | `Anthropic accepted the key for <model>` |
| authentication error | `the Anthropic key was rejected` |
| permission or not-found error | `this key cannot use <model>` |
| another status | `the Anthropic API answered HTTP <code>` |
| connection error or timeout | `could not reach the Anthropic API` |
| no `anthropic` package | `the server cannot check Anthropic keys: envs/web needs anthropic==1.15.0` |

### When a request needs the key

`jobs.key_needed(J, job, first)` says whether a run from `first` runs a stage that takes the key:

1. A start after `align` counts from `align` when the outputs of `align` are missing.
2. The run runs `align` when it starts at or before `align` and the `align` record is not done with its outputs.
3. A start after `vomp` counts from `vomp` when the run runs `align` and VoMP's output is missing.
4. The estimate stage needs the key when the run runs `align`, because `align` writes `summary.json` again without
   the estimate.
5. Any other keyed stage at or after the start needs the key unless its record is done with its outputs. A skipped
   record needs the key too, unless `steps.skip` still gives a reason.

The `continue` route asks for the key in more cases. A start at or before `select`, a stale scale, another agent or
another LiDAR geometry mode reruns stages that take the key. In these cases `held_key` needs a key in the body, or a
key that the Runner holds for the job's agent. Without either, the route answers 400:

```text
the server holds no <provider> API key for this job (it restarted, the agent changed,
or the job finished, which drops the key); paste the key again
```

A job that reaches a keyed stage without a key does not fail. It waits in `review` with the warning `jobs.NO_KEY`.
The warning says that the server no longer holds the key, and it asks the user to paste the key again and press
Build. A retry of a done job's 360 video runs only `turntable` and `package`, so it needs no key.

## The HTTP routes

All job routes first test the job id and answer 404 `no such job` for an unknown id. A refused request gets a JSON
answer `{"detail": <message>}` with its status code. A request on a busy job gets 409 `the job is <status>`. A
refusal by the Runner gets 409 with its message.

A request body must be a JSON object. A body that does not parse, or that nests deeper than the parser goes, gets 400
`the request body is not JSON`. A body that is not an object gets 400 `the request body is not a JSON object`.

FastAPI's documentation pages (`/docs`, `/redoc` and `/openapi.json`) are off, and so is its telemetry. The server
parses every body itself.

| Method | Path | Purpose |
|---|---|---|
| GET | `/` | the page, `static/index.html` |
| GET | `/help.html` | the help page, open without the cookie |
| GET | `/demos.html` | the demo gallery |
| GET, HEAD | `/demos/{name}/{file}` | a file that a demo lists |
| GET | `/static/{name}` | `app.js`, `style.css` or `demos.js` only |
| PUT | `/api/upload?name=N` | upload an input and make a job |
| GET | `/api/jobs` | the list of jobs |
| GET | `/api/jobs/{id}` | one job with its progress, files and agent result |
| DELETE | `/api/jobs/{id}` | delete the job folder |
| GET | `/api/jobs/{id}/frames` | the analysis result |
| GET | `/api/jobs/{id}/thumb/{idx}` | one thumbnail |
| POST | `/api/jobs/{id}/topic` | choose a bag's camera topic |
| PUT | `/api/jobs/{id}/calibration` | upload a bag's calibration |
| DELETE | `/api/jobs/{id}/calibration` | remove the calibration |
| POST | `/api/jobs/{id}/start` | queue the build with its settings |
| GET | `/api/jobs/{id}/selection` | the view selection for the review |
| POST | `/api/jobs/{id}/overrides` | select again with the review's choices |
| GET | `/api/jobs/{id}/parts` | the part list and its images |
| POST | `/api/jobs/{id}/parts` | confirm an edited part list |
| POST | `/api/jobs/{id}/continue` | Build, Retry, or a run again from a stage |
| POST | `/api/jobs/{id}/cancel` | cancel the job |
| GET | `/api/jobs/{id}/events` | the server-sent event stream |
| GET, HEAD | `/api/jobs/{id}/file/{path}` | a served file of the job |

The pages, the static files, the demo files and the job files have `Cache-Control: no-cache`. So the browser takes a
new `app.js` after an update. Thumbnails have `Cache-Control: private, max-age=86400`. The demo routes serve the
gallery that `--demos` names (see the chapter "The browser interface and the demo gallery").

### The upload route

`PUT /api/upload?name=N` takes the file as the raw body. The route tests these rules in order:

1. The name has 1 to 200 characters, else 400 `name the file: ?name=<file name>`.
2. The saved name has a known suffix, else 415 with the list of suffixes.
3. A `Content-Length` header holds a whole number, else 411 `send the file with a Content-Length header`. A chunked
   upload would skip the free-space test, and the page always sends the header.
4. The size is at most 20 GB, else 413 `the file is larger than 20 GB`. A GB here is 2^30 bytes.
5. The runs folder has enough free space, else 413 `the server has <x> GB free and this upload needs <y> GB`.

The free space must be 1.2 times the size plus 2 GB. A zip needs 2.2 times the size plus 2 GB, because the `frames`
stage unpacks it next to the zip. A header of more than 15 digits counts as 10^15 bytes, which is over every limit.

Then the Runner makes the job folder. The route streams the body in chunks into `<name>.part`, created exclusively
with mode 0600. A body that grows past 20 GB gets 413, and an empty body gets 400 `the upload is empty`. At the end
`os.replace` moves the part file to its name.

Any error, also a dropped connection, deletes the job folder. A dropped connection gets 400 `the upload was cut off`.
Success starts the analysis and answers `{"id", "bytes"}`.

### The job list and the job record

`GET /api/jobs` lists every folder whose name is a job id and whose `job.json` reads. Each row has `id`, `created`,
`status`, `prompt`, `video` (the saved name) and `kind`. The status is `uploading` while the upload runs.

`GET /api/jobs/{id}` answers `job.json` with these added fields:

| Field | Content |
|---|---|
| `kind` | the input kind |
| `parts_mode` | the parts mode, which is `user` for a job without an agent |
| `parts_review` | true while the job waits for its part list |
| `calibration` | a summary in place of the stored record, or null |
| `preview` | the preview video record with `seek`, or `{error}`, or `{missing: true}`, or null |
| `lidar_current` | `steps.done("lidar")` for a job with LiDAR whose `lidar` record is done, else null |
| `lidar_stale` | `calibration` or `estimator` while `lidar_current` is false, else null |
| `progress` | `jobs.progress`: every stage with `gpu`, `seconds` and `progress` |
| `files` | the served outputs that exist |
| `sizes` | the size in bytes of each such file |
| `agent_result` | chosen keys of `agent/result.json`, or null |

The calibration summary holds `name`, `bytes`, `translation_m`, `rotation_deg`, `has_intrinsics`, `camera_axes`,
`time_offset_s` and `lidar_topic`. `translation_m` is the length of the translation of `T_cam_lidar`, to 4 decimals.
`rotation_deg` is the angle of its rotation, to 2 decimals. `lidar_stale` says `calibration` when the record's
calibration hash differs from the job's, else `estimator`.

`files` holds the entries of `server.OUTPUTS` that resolve. Then come `run/lidar/<i>.glb` in the order of `i`. While
`pool/lidar.json` says that the scale failed, `lidar/cloud/<view>.glb` follows. `sizes_of` measures each file once
and leaves out a file that disappears meanwhile.

`agent_result` always holds `source`, `verdict`, `reason`, `limitations` and `exit`. It adds `agent`, `model`,
`turns`, `tokens`, `cost_usd`, `mode`, `counts`, `joints_delivered`, `simulations`, `rounds`, `requirements`, `judge`,
`candidate` and `surface` when the result has them. When the result lists `result.json` in `key_found_in`, the reason
becomes `left out: the agent's result held the API key`, and the limitations become empty.

The preview record comes from `frames/meta.json` `preview` without its `moved` table. `seek` maps each pick of
`selection.json` to the frame that the preview shows for it and that frame's time. The preview keeps every
`stride`-th frame. So the frame is the kept frame at or before the pick. The chapter "Inputs: video, rosbag and Stray
Scanner" describes the preview video.

### Deleting a job

`DELETE /api/jobs/{id}` deletes the whole job folder and drops the key held for the job. It answers 409 while the job is
uploading or busy. The answer is `{"deleted": <id>}`.

### The frames and the thumbnails

`GET /api/jobs/{id}/frames` answers `frames/meta.json`, with `frames/pool.json` as `pool` once the pool exists. Before
the analysis it answers 404 `the frames are not analyzed yet`. `GET /api/jobs/{id}/thumb/{idx}` answers
`frames/thumbs/<idx>.jpg`, where `idx` is a whole number. A missing thumbnail gets 404 `no thumbnail of frame <idx>`.

### The topic route

`POST /api/jobs/{id}/topic` takes the body `{topic}`. The job must be idle, a rosbag job, and neither in `review`
nor `done`. The topic must be one
of the camera topics in `frames/topics.json`, else 400. A video or Stray job gets 409, with its kind in the message.
The route calls `submit_analyze` with the topic and answers `{"status": "analyzing", "topic"}`.

### The calibration routes

`PUT /api/jobs/{id}/calibration?name=N&lidar_topic=L` takes a bag's LiDAR-camera calibration as the raw body. The
route tests these rules:

1. The name has 1 to 200 characters, else 400.
2. The saved name ends in `.yaml`, `.yml` or `.json`, else 415.
3. The file has at most 64 KB (65,536 bytes), else 413. The route tests the header and the streamed body, so it
   never holds more than the limit.
4. The job is not uploading, is idle, and is a rosbag job. A Stray job gets 409, because its depth is aligned with
   the color camera. A video job gets 409 too.
5. A job with LiDAR that waits for its part list gets 409. A new scale would block the list's confirmation.
6. The file is not empty, else 400.
7. `L`, when given, is one of the bag's LiDAR topics, else 400 with the reason.
8. `lidar_scale.read_calibration` parses the file. Its reason, cut to 300 characters, gives a 400.

Then, under the Runner's lock, the route tests the job again and writes the file. It makes `lidar/` and
`lidar/calibration/` with mode 0700 and deletes the old calibration. It writes the file exclusively with mode 0600
and stores the record in `job.json`. The second test makes sure that no Start or second upload comes between the test
and the change. The answer is the summary. `DELETE /api/jobs/{id}/calibration` removes `lidar/calibration/` and sets `calibration`
to null, under the lock and with the same tests.

### The start route

`POST /api/jobs/{id}/start` takes the build settings in its body. The route answers 409 for a busy job and for a
job whose input is not analyzed.
Then it tests each setting:

| Field | Rule | Default |
|---|---|---|
| `mode` | `manual` or `auto` | none: required |
| `prompt` | a string of 1 to 60 characters after trimming, with an ASCII letter or digit | none: required |
| `n_views` | a whole number from 2 to 12, not a boolean | 6 |
| `picks` | distinct frame numbers from 0 to n − 1, and 2 to 12 of them in manual mode | `[]` |
| `view0` | null, or one of the picks in manual mode, or any frame in auto mode | null |
| `auto_continue`, `turntable`, `undistort` | true or false | false |
| `undistort` true | a rosbag job whose calibration gives `K`, `D` and `distortion_model` | |
| `lidar_geometry` | `off`, `inspect` or `sculpt` | the job's |
| `agent` | `astra`, `opus`, `fable` or `none` | `astra` |
| `effort` | null, `low`, `medium`, `high`, `xhigh` or `max`, and only `xhigh` for astra | null |
| `articulated`, `parts_mode`, `parts`, `split` | must pass `jobs.parts_settings` | false, `vlm`, `[]`, absent |
| `lidar` | must pass `jobs.lidar_settings` | the job's own for a Stray job, else null |
| `api_key` | must pass `check_key`, unless the agent is `none` | |

The picks and view 0 name frames of the input, as the user clicked them. The `extract` stage snaps each to the
sharpest frame within 0.25 s. The route tests every setting before the key, so a wrong setting costs no request to
a provider. A refused part list gets a reason from `part_reason`. A quoted value of more than 40 characters becomes
its first 37 characters and `...`, and the whole reason is cut to 200 characters (`PART_REASON`).

`jobs.parts_settings` gives `{articulated, parts}` in the form that the build runs with:

- `articulated` must be a boolean, and `parts` must be an object.
- A job without an agent uses mode `user`, because there is no VLM.
- An articulated job in mode `user` needs a list that passes `harpor.parts.propose.validate`. The VLM modes start
  without a list, and a rigid job keeps none.
- `split: false` needs an articulated job with an agent, because the agent then cuts every part.

`jobs.lidar_settings` gives null, `{kind: rosbag, topic}` or `{kind: stray}`. It refuses with a plain reason in
these cases:

- A video job asks for LiDAR, a Stray job asks for anything other than its depth, or a bag job asks for Stray's.
- The topic is not a usable LiDAR topic of `frames/topics.json`, or the bag's camera topic is not chosen yet.
- The calibration was uploaded for another LiDAR topic.
- The bag's transform tree (TF) does not link the camera to the LiDAR, and no calibration was uploaded.
- The calibration's `K` is for images of another aspect ratio than the camera topic's.
- The bag, or a Stray job's export, is no longer on the server.
- Neither the calibration's `K` nor the camera topic's `camera_info` gives the intrinsics.

The last test opens the bag, so the route runs it outside the Runner's lock. The route then calls `submit_build`
with the calibration hash that it tested, and answers `{"status": "queued", "key": <message>}`. Without an agent,
the message is `no key: the agent is turned off`.

### The selection route

`GET /api/jobs/{id}/selection` answers `selection.json`, or 404 `the views are not selected yet`. It adds these
fields:

- `sam3`: for each pool frame, its SAM 3 instances with index and score, `picked`, `pick`, whether a mask exists,
  and its warnings.
- `check_dir`: `scene/sam3_<slug>/check`.
- `overrides` and `view0` from `job.json`.
- `lidar`: for a job with LiDAR, a short form of `pool/lidar.json` (`lidar_compact`), else null.

The short form holds `ok`, `s`, `reason`, eight view counts and `spread_rel`. It also holds `source`, the extrinsic's
source, `calibration_changed`, `estimator_changed`, `warnings`, every view's name, scale, points used and status, and
`check_dir` (`lidar/check`).

### The overrides route

`POST /api/jobs/{id}/overrides` takes `{locked, excluded, instance, view0, agent?, api_key?}`, and the job must be
idle. The pool and the SAM 3
record must exist, else 409 `the frame pool has no masks yet`. `locked` and `excluded` are lists of distinct pool
names such as `f00012`, and no name is in both. `instance` maps pool names to `none`, `K` or `K,L`, with numbers of
at most 3 digits. Each number must be below the count of instances that SAM 3 found. `view0` is null or a pool name.

The run starts from `masks` when the instances changed, else from `select`. A run from `masks`, or a run with a
stale scale, includes the `lidar` stage. For such a run, the route first tests the job's LiDAR settings, as the start
does, and refuses with the reason before anything is deleted. A key in the body is tested and held. The answer is
`{"status": "queued", "from": <stage>}`. The job stops in review again when it was in review or `auto_continue` is
off.

### The parts routes

`GET /api/jobs/{id}/parts` answers `articulated`, `noun`, the job's `parts` with its mode, and `waiting`. It also answers `proposal`
(`run/proposal.json`) and `photo`, the check image of view 0, which is the photo that the VLM sees. `checks` lists the
check images of the part masks in view order. Only images that the file route serves appear.

`POST /api/jobs/{id}/parts` takes `{parts, api_key?}`. It works only while the job waits for its part list. Else
it answers 409 `the job does not wait for its part list`. `parts` must be a list, and it must pass `propose.validate`, else 400 with the reason. The agent stage
runs after the parts, so the route needs a key in the body or a held key. The run resumes from `parts` with the
confirmed list, and the answer names `parts` as its start.

### The continue route

`POST /api/jobs/{id}/continue` takes `{from?, agent?, api_key?, lidar_geometry?}`, and the job must be idle. Without `from`, the run starts
from `sam3d`, which is the Build of the review. `from: "frames"` analyzes the input again, without a key. It gets 409
when the input is already analyzed or the uploaded file is gone. Any other `from` must be a build stage, else 400.

The route compares the agent and the LiDAR geometry mode with the job's. A run from `lidar` or earlier, or a run
with a stale scale, gets the LiDAR test of the overrides route. The route asks for the key by the rules of the API
key section. While the job waits for its part list, a continue
without `from` confirms the VLM's list as it is. The answer names the stage that the run starts from. That stage can
be earlier than `from`, for example `agent` after a change of agent, or `propose` for a job cancelled at its list.

### The cancel route

`POST /api/jobs/{id}/cancel` calls `Runner.cancel` and answers `{"status": <status>}`. A job that is neither busy nor in review keeps
its status.

### The file route and the allowlist

`GET` or `HEAD /api/jobs/{id}/file/{path}` serves a file only when the path matches the allowlist `server.ALLOW`.
Each path segment of the pattern consists of word characters, so `..`, an absolute path or a backslash never match.

| Pattern | Content |
|---|---|
| `frames/thumbs/<n>.jpg`, `frames/topic_previews/<n>.jpg`, `frames/topics.json`, `frames/preview.mp4` | the analysis |
| `pool/lidar.json`, `lidar/check/f<5 to 9 digits>.jpg`, `lidar/cloud/f<5 to 9 digits>.glb` | the LiDAR scale |
| `scene/sam3_<word>/check/<name>.jpg` | the SAM 3 check images |
| `run/input/images/<1 to 3 digits>.png`, `run/lidar/<1 to 3 digits>.glb`, `run/overlay_<n>.png`, `run/posed.glb` | the run of the views |
| `run/parts.glb`, `run/parts.json`, `run/proposal.json`, `run/parts/sam3/check/<word>.jpg` | the parts |
| `refined.glb`, `physics/aligned.glb`, `turntable/turntable.mp4` | the meshes and the video |
| `physics/summary.json`, `physics/mjcf/mjcf.json`, `physics/urdf/model.urdf`, `run/placement.json` | the physics |
| `selection.json`, `results.zip`, `agent/evidence.json`, `logs/<word>.log` | the rest |

`server.resolve` adds these rules:

- `lidar/cloud/` is served only while `pool/lidar.json` says that the scale failed. With a scale, the views used have
  their points in `run/lidar/`.
- `refined.glb` is the agent's binary GL Transmission Format (GLB) file from `steps.agent_glb`. That function refuses
  a fallback verdict, a file listed in `key_found_in`, a symbolic link and a file outside `agent/s`.
- `agent/evidence.json` is not served while `control/evidence.json` of the session is listed in `key_found_in`.
- The path must resolve to a regular file inside the job folder, after every symbolic link.

A refused path gets 404 `not a file of this job that the app serves`. The answer type comes from the suffix:
`model/gltf-binary`, `image/jpeg`, `image/png`, `application/json`, `application/zip`, `text/plain; charset=utf-8`,
`application/xml` or `video/mp4`. `results.zip` comes as a download named `<job_id>_results.zip`. A `Range` request
gets 206 with `Content-Range`, and 416 when it starts past the end, so the page can seek in a video.

## The event stream

`GET /api/jobs/{id}/events` sends server-sent events (SSE) with the type `text/event-stream`. It also sends
`Cache-Control: no-cache` and `X-Accel-Buffering: no`. The stream looks at the job every 0.5 s with `tick`. Three
events exist:

```text
event: state
data: {"status": ..., "current": ..., "error": ..., "warnings": ..., "stages": [...]}

id: masks:20481
event: log
data: {"stage": "masks", "text": "<whole lines of the log>"}

event: end
data: {"status": "review"}
```

- `state` comes when the state changes. It holds `status`, `current`, `error`, `warnings`, `key_ok`, `agent`,
  `articulated`, `parts_mode`, `parts_review` and `stages`.
- `stages` holds the progress records without `seconds`, a value that grows on every look. A running stage alone
  then sends no new state.
- `log` carries whole lines of a stage log, up to 64 KB per look. A line longer than that comes cut. The event id is
  `<stage>:<byte offset>` after the text.
- `end` comes when the job is not busy and a look finds nothing new to send.
- After 15 s without an event, the stream sends the comment line `: ping`.

A new client starts at the newest run of the stage that started last. The newest run begins at the last `== `
header of that log. The stream follows the stage logs in the order in which the runs started. So a stage that ran
between two looks is not skipped. When the cursor moves to a new run of the same stage, it never goes back before
the bytes already sent.

A browser that reconnects sends `Last-Event-ID`. `parse_event_id` accepts `<stage>:<offset>` when the stage is a
stage name, the offset has 1 to 15 digits, and the stage has a start time. Anything else starts the client over as a
new client. So the stream sends no line twice after a reconnect.

## The 360 video

The `turntable` stage renders a 360 video of the finished object when the job asks for it (`turntable: true`). The
stage runs on the GPU and is optional. It runs after `urdf` and before `package`.

### render

`python -m harpor.webapp.turntable render --job J --sif SIF` runs in `envs/sam3d`. `--blender CMD` replaces the
container and Blender. The tests pass the fake Blender of `harpor.agent.fake_agent` there. The step works in this
order:

1. `source` reads `physics/up.json` `glb`, which is the GLB that physics used, and `physics/aligned.json`
   `T_s_from_w`. Without either file, or with a matrix that is not 4×4, the step stops with `run align first`.
2. The GLB must exist, must not be a symbolic link and must lie inside the job folder. Else the step stops with the
   reason. The GLB never holds the key, because `steps.next_glb` gives the agent's GLB only through `agent_glb`.
3. The matrix is `UPRIGHT_TO_W @ T_s_from_w`. It turns the GLB upright into the Blender script's frame W.
4. The step deletes `J/turntable` and makes `J/turntable/frames`.
5. The step writes `J/turntable/args.json` and runs Blender, with its log in `J/turntable/blender.log`.
6. The step writes `J/turntable/render.json`.

`UPRIGHT_TO_W` maps the upright frame S (z up, the long side on x) into W (y down). It keeps x, sends the z of S to
the −y of W and the y of S to the z of W. The camera then sees the long side of the object in frame 1. The video
shows the object and pose of `aligned.glb` with the GLB's own materials. The frames S and W belong to the chapter
"Coordinate frames and shared helpers".

Blender runs in the agent's sandbox (`controller.sif_blender`). The container sees `J/turntable` read-write, the GLB
read-only and the Blender scripts read-only, each at its path on the host. A docker container has no network,
because Blender needs none. The command is `tools.blender_argv`:

```bash
<container> blender -b --factory-startup --python-exit-code 1 \
    --python harpor/agent/blender/turntable.py -- J/turntable/args.json
```

| `args.json` key | Value | Meaning |
|---|---|---|
| `assets` | `[{path, matrix}]` | exactly one GLB and its 4×4 matrix |
| `frames_dir` | `J/turntable/frames` | the folder of the PNG frames |
| `frames` | 240 | the number of frames (`FRAMES`) |
| `fps` | 30 | frames per second (`FPS`) |
| `panel` | 720 | the side of the square frame, in pixels (`SIDE`) |
| `samples` | 32 | the render samples of each pixel (`SAMPLES`) |
| `elevation` | 20 | the camera's angle above the horizontal, in degrees (`ELEVATION_DEG`) |

Blender runs in its own process group for at most 1,200 s (`RENDER_TIMEOUT_S`). A timeout kills the group. A thread
counts the PNG files every 2 s and prints `PROGRESS` up to 0.9, only when the value changes. The render step fails
with one of these reasons, which name `turntable/blender.log`:

- `Blender took longer than 1200 s`
- `Blender did not start: <error>`
- `Blender failed (exit <code>)`
- `Blender wrote <n> of 240 frames`

`render.json` holds `glb` (relative to the job folder), `glb_rule`, `matrix`, `frames`, `side`, `fps`,
`elevation_deg` and `render_s`. The rule stays in this record only. An agent-off rule such as `turned off: ...`
would read on the page as if the video were off. The step then prints a line with the GLB, the frame count, the side
and the render time. `main` installs `tools._on_sigterm` for SIGTERM, so a Cancel also kills Blender's process group.

### The Blender script

`harpor/agent/blender/turntable.py` renders one turn of one GLB as PNG frames. Its defaults are 180 frames, 30
frames per second, 640 pixels, 32 samples and an elevation of 0°. The web app passes the values of the table above.
The script works in this order:

1. It starts from empty factory settings, with linear interpolation for new keyframes.
2. It sets the Cycles engine on the GPU with OptiX, every device on, a seed of 0 and denoising on. The view transform
   is Standard.
3. It sets a world of plain light gray (0.82 in each channel) and one sun light of energy 3.0.
4. It imports the GLB and applies the asset matrix to each object without a parent.
5. It finds the box of all mesh points. An empty object, the pivot, sits at the box center, and every root object
   becomes a child of the pivot.
6. It keys the pivot's turn about the y axis: 0 at frame 1 and minus one full turn (−2 pi radians) at frame `FRAMES + 1`. That frame is not
   rendered, so the video loops without a repeated frame. The linear keys give a constant speed.
7. It places the camera with a field of view of 30° on a square panel.
8. It renders the animation into `frames_dir/0001.png`, `0002.png` and so on, as 8-bit RGB PNG files. Persistent
   data keeps the scene's data from frame to frame.

The camera distance is `1.3 r / tan(15°)`, where r is half the diagonal of the box. The panel is then 2.6 r wide at
the center plane. The sphere of radius r then has an angular radius of about 12°. So the turning object fits inside
the 15° half-angle of the view from every direction.

The eye sits at `center + dist × (0, −sin e, −cos e)` and looks at the center along +z of W,
from the elevation e above. The clip range is from 0.001 to 1,000 times the distance. The script stops with an
assertion when `args.json` does not give exactly one asset and a `frames_dir`.

### encode

`python -m harpor.webapp.turntable encode --job J` runs in `envs/web`. `envs/web` has no trimesh, so this step must
not import `harpor.agent.controller`. The step works in this order:

1. It reads `render.json` and the sorted frames. Without them it stops with
   `no frames to encode: the render step did not finish`.
2. It rounds the frame size down to even sides, because the yuv420p pixel format needs even sides.
3. It encodes H.264 with libx264 into `.tmp_turntable.mp4`. The constant rate factor (CRF) is 23, and the preset is
   `veryfast`.
4. It decodes the file again and counts its frames. A count other than the number of PNG files stops the step, so
   `turntable.mp4` exists only when it holds every frame.
5. It moves the file to `turntable/turntable.mp4` and deletes the frames.
6. It writes `turntable/turntable.json`, the done marker, last.
7. It prints `PROGRESS 1` and a line `360 video: <frames> frames, <w>x<h>, <s> s, <size>`.

The encode follows the preview encode of `video.py`. Frame i gets the time stamp i in a time base of `1/30` s. A
keyframe comes every 60 frames, which is every 2 s. The MP4 file has its index first (`movflags +faststart`), so a
browser plays it before the download ends. The 240 frames at 30 frames per second last 8 s and show one turn, so the
video loops. A CRF of 23 is sharper than the preview's 28.

`turntable.json` holds the keys of `render.json` and the probe's `codec`, `pix_fmt`, `width`, `height`, `frames` and
`seconds`. It also holds `bytes` and `encode_s`.

### Failure and retry

A failed `turntable` stage gets the status `failed` with its reason. The job gets the warning `360 video: <reason>`,
and the build goes on to `package`. So the job ends `done`, and `results.zip` has no video.

The page shows Retry on such a job. The retry posts `continue` from `turntable`, and `Runner.resume` runs `turntable`
and `package` again. A Cancel during the video still cancels the job, and `package` then waits for the next run. The
README notes that the upright turn, the render time and the file size are not yet verified on ICE.

## The package step and results.zip

`python -m harpor.webapp.jobs package --job J` writes `J/results.zip`. It runs in `envs/web` as the last stage.

| Name in the zip | Source | Present when |
|---|---|---|
| `posed.glb` | `run/posed.glb` | always |
| `refined.glb` | the agent's GLB (`steps.agent_glb`) | the agent gave one |
| `parts.glb`, `parts.json` | `run/parts.glb`, `run/parts.json` | an articulated job |
| `proposal.json` | `run/proposal.json` | an articulated job |
| `aligned.glb` | `physics/aligned.glb` | always |
| `turntable.mp4` | `turntable/turntable.mp4` | the job asked for the video, and it worked |
| `summary.json` | `physics/summary.json` | always |
| `placement.json`, `selection.json` | `run/placement.json`, `selection.json` | always |
| `lidar.json` | `pool/lidar.json` | a job with LiDAR |
| `agent_result.json` | `agent/result.json` | the agent ran |
| `evidence.json` | `agent/evidence.json` | a session in rounds |
| `mjcf/...`, `usd/...`, `urdf/...` | every file under `physics/mjcf`, `physics/usd`, `physics/urdf` | a job with an agent |

`physics/up.json` `glb_rule` says whether physics used the agent's GLB. The package step leaves out every file that
can hold the key:

- It leaves out every file of the session folder `agent/s/` that `agent/result.json` lists in `key_found_in`.
- It leaves out `agent_result.json` when `result.json` is listed, and `evidence.json` when `control/evidence.json` is
  listed. Those two files are scrubbed copies of the listed files.
- It leaves out `aligned.glb`, `turntable.mp4` and the files of `mjcf/`, `usd/` and `urdf/` when the GLB that physics
  used is such a file. Those outputs copy the GLB's geometry or show it.
- It leaves out symbolic links.

The step writes `.results.zip.tmp` with deflate compression and moves it to `results.zip`. It prints
`results.zip: <n> files, <x> MB` and the names that it left out because they hold the key. It prints `missing: <name>`
for a missing `posed.glb`, `aligned.glb` or `summary.json`. A missing file does not fail the step.

## The terminal command

`python -m harpor.webapp.run` runs a whole job in one terminal, with no web server and no browser. It runs in
`envs/web` on the GPU machine, from the repository root, also inside the docker image or a Slurm job.

```bash
python -m harpor.webapp.run INPUT [--prompt NOUN] [settings]
python -m harpor.webapp.run --resume ID [answers]
```

The command makes a job folder the way an upload does. Then it runs the web app's own code in its process and calls
the routes directly, through `httpx.ASGITransport`. It opens no port, and the token gate is not in the path. So every
setting passes the page's tests, and every stage is the Runner's stage. Only the watching and the printing are new.

### Flags

| Flag | Default | Meaning |
|---|---|---|
| `INPUT` | none | a video, a rosbag or a zipped Stray Scanner export |
| `--resume ID` | none | go on with a job |
| `--prompt NOUN` | none | the object noun, without which the command stops after the analysis |
| `--camera-topic T` | none | a bag's camera topic |
| `--lidar-topic T` | none | a bag's LiDAR topic, for the metric scale |
| `--calibration F` | none | a bag's LiDAR-camera calibration (`.yaml`, `.yml` or `.json`) |
| `--no-lidar` | off | turn off the depth of a Stray Scanner capture |
| `--n-views N` | the Start route's 6 | how many views to select, 2 to 12 |
| `--picks FRAMES` | none | choose 2 to 12 views, such as `12,80,150` |
| `--view0 F` | none | the frame of view 0, or in a review a pool frame such as `f00012` |
| `--review` | off | stop after the views are selected |
| `--turntable` | off | render the 360 video |
| `--undistort` | off | turn a bag's frames into pinhole images with the calibration |
| `--lidar-geometry MODE` | the job's, `inspect` | `off`, `inspect` or `sculpt` |
| `--agent` | `none` | `astra`, `opus`, `fable` or `none` |
| `--effort` | each model's own | `low`, `medium`, `high`, `xhigh` or `max`, and only `xhigh` for astra |
| `--articulated` | off | build an object with moving parts |
| `--parts F` | none | the part list as a JSON file, or on a resume a replacement list |
| `--edit-parts` | off | stop after the VLM's part list |
| `--no-split` | off | skip the split of the mesh, so that the agent cuts every part |
| `--key-file F` | `~/.config/harpor/openai.env` or `anthropic.env` | the agent's key file |
| `--lock FRAMES` | none | on a resume: always use these views (repeatable) |
| `--exclude FRAMES` | none | on a resume: never use these views (repeatable) |
| `--instance FRAME=K` | none | on a resume: use SAM 3's instance `K`, `K,L` or `none` (repeatable) |
| `--runs DIR` | `WEBAPP_RUNS`, else `$G/webapp_runs` | the runs folder |

A `--parts` file holds a JSON list of parts (`[{name, parent, joint, count}]`) or an object with a `parts` list,
such as a copy of `run/proposal.json`. `--lock` and `--exclude` take frames such as `12` or `f00080`, or lists such
as `12,f00080`. A frame number becomes the pool name `f00012`.

### Tests before anything runs

For a new input, `main` runs these tests before it makes a Runner. A resume of a job whose build has not started runs
the same settings tests with the job's input kind. A failed test prints the reason and exits with code 2.

- The command needs exactly one of an input and `--resume`.
- The input must be a non-empty file with a known suffix.
- `--camera-topic`, `--lidar-topic` and `--calibration` are for a rosbag. `--no-lidar` is for a Stray capture, and
  it does not go with `--lidar-topic`.
- `--calibration` needs `--lidar-topic`, an existing file and a calibration suffix.
- `--picks` takes frame numbers such as `12,80,150`. `--view0` takes one frame, such as `12` or `f00012`.
- `--lock`, `--exclude` and `--instance` answer a view review, so they belong to a resume of a started build.
- `--key-file` and `--effort` need an agent, and astra takes only `--effort xhigh`.
- `--parts` and `--edit-parts` need `--articulated`, and they do not go together.
- `--no-split` needs `--articulated` and an agent. `--edit-parts` needs an agent. An articulated job without an
  agent needs `--parts`.
- A `--parts` list must pass the Start route's part test.

### The flow of a new job

1. When `--prompt` is given, the command reads the agent's key and tests it, so that a bad key costs no stage.
2. The command makes the job and prints `job <id> in <J>`.
3. The command puts the input into the job folder as a hard link. On another file system, it copies the file
   through a `.part` file of mode 0600 and prints `copying <src> into the job folder`.
4. The analysis starts. The command prints a line for each stage that changes and for each 10% of a running stage.
5. A camera topic from `--camera-topic` that differs from the job's topic goes to the topic route.
6. Without `--prompt`, the command prints what the analysis found and the next command, and exits with code 3.
7. A `--calibration` goes to the calibration route.
8. The command posts the Start route with the settings and follows the build until the job stops.

The command takes no size limit and no free-space test, because the person chose this machine's disk. A symbolic link
as the input keeps its own name. A failed copy deletes the job and exits with code 1. The Start body sets `mode` to
`manual` when `--picks` is given and sets `auto_continue` to the opposite of `--review`. The agent is `none` unless
`--agent` names one.

### Stops and the next command

The command never asks a question. When a job needs a person, it prints what to look at and the exact next command,
and it exits with code 3.

- A bag with several camera topics: the command lists the topics and prints the command with `--camera-topic TOPIC`.
- No `--prompt`: the command prints the frame count and the folder of the thumbnails. It prints the command with
  `--prompt NOUN` and suggests `--picks` for a manual choice.
- The view review: the command prints each view with its time and quality, and each left-out candidate with the
  reason. It prints the LiDAR scale and the folders of the check images. Then it prints the command that goes on.
- A failed automatic selection: the command prints `the automatic selection needs help`, the command with a view
  answer, and `or start a new job with --picks`.
- The part list: the command prints each part with its joint, parent, count and axis hint. It prints the photo that
  the VLM saw, the command that accepts the list, and the command with `--parts EDITED.json`.

Each printed command starts with the full path of the Python interpreter and `-m harpor.webapp.run --resume ID`. It
repeats `--runs` and `--key-file` when they were given. Before the build starts, it also repeats every setting that
was given, because `job.json` does not hold the settings yet.

### The rules of --resume

`--resume ID` takes the next step for the job's state:

- An unknown job stops with `no job <id> in <RUNS>` and code 2.
- Before its build starts, a job takes the settings of the resume, with the tests of a new job. A failed or
  cancelled analysis runs again, or runs on the given `--camera-topic`.
- After the build starts, the job keeps its settings. Only `--calibration`, `--parts` and `--view0` stay allowed, and
  the job's own agent counts as no change. Another setting stops with
  `the build of job <id> has started, so it keeps its settings. Start a new job to use <flags>`.
- A done job refuses `--calibration`, `--parts` and the view answers:
  `job <id> is done. Start a new job to change it`. A done job whose 360 video failed runs `turntable` and `package`
  again. Any other done job prints its results and runs nothing.
- `--calibration` needs a job with a LiDAR topic. The new file goes to the calibration route, and the run starts
  again from `lidar`.
- `--lock`, `--exclude`, `--view0` and `--instance` add to the earlier choices and select again. A frame moves from
  excluded to locked, or back, when a flag names it.
- `--parts` needs a job that waits for its part list, and replaces the list.
- A job in review goes on with Build, which also accepts a waiting part list. A failed selection cannot go on and
  prints its help again.
- A failed or cancelled job goes on from the first stage that is not done or skipped, as the page's Retry does. A job
  stopped at an unconfirmed part list goes back to `propose`.

The resume reads the key again when the next step needs it. The step needs it for view answers, a calibration, a scale
that is not current, or a start for which `key_needed` is true. A key error stops with
`cannot read the <provider> API key: <reason>` and code 2.

### Keys of the terminal command

The key of astra, opus or fable comes from `--key-file`, or from `~/.config/harpor/openai.env` (astra) or
`anthropic.env` (opus and fable). The file uses the `KEY=VALUE` format. `local_key` reads the `OPENAI_API_KEY=` or
`ANTHROPIC_API_KEY=` line, with an optional `export ` and optional quotes. The file must belong to this user with
mode 0600, in a folder of mode 0700, and must not be a symbolic link. The command reads the file again on each resume
and never prints the key. An error names the file and the line, never the text.

The command uses its own key folder for each runs folder. Its name is the default key folder's name plus `-run-` and
the first 12 hex digits of the SHA-256 hash of the runs folder path. So a server's key files survive the command, and
a key file that a killed run left goes with the next run. The command deletes the empty folder at its end.

### Signals and the holder

Ctrl-C, SIGTERM and a closed terminal cancel the running stage and leave a job that can resume. The command sets
`server._exit_on_sigterm` for SIGTERM and SIGHUP, unless SIGHUP is already ignored, as under `nohup`. Under `nohup`,
the job goes on after the terminal closes. Each stage runs in a new session, so a key press in the terminal reaches
only the command, which then cancels the stage.

At its end, the command ignores the three signals, so a second Ctrl-C does not cut the cleanup short. The command
cancels a busy job and waits up to 15 s for it to stop. Then the Runner shuts down. For a job that was busy, the
command prints the last stage changes and the command that goes on.

The Runner sees a live holder of a runs folder by `harpor.webapp` in its command line, so this module must stay in
that package. While the command runs, a server or a second command on the same runs folder refuses to start. The
command refuses in the same way while one of them runs.

### Exit codes and messages

| Code | Meaning |
|---|---|
| 0 | the job is done |
| 1 | the job failed or was cancelled, or the input could not be put into the job folder |
| 2 | bad arguments, or a route refused a setting |
| 3 | the job waits for a person |
| 128 + signal | the command stopped after Ctrl-C (130), SIGTERM (143) or SIGHUP (129) |

A refusal by another holder of the runs folder stops the command with that message and Python's exit status 1.

| Message | When |
|---|---|
| `<stage>: <status> after <s> s: <note>` | a stage changes its status |
| `<stage>: <n>%` | a running stage passes another 10% |
| `warning: <text>` | the job has a warning |
| `the job failed: <error>` and `log file: <path>` | the job failed |
| `the job is <status>` | the job stopped for another reason, such as a cancel |
| `to go on: <command>` | the command that continues the job |
| `agent: <verdict>: <reason>` | the job is done and the agent gave a result |
| `results: <J>/results.zip` | the job is done |
| `cancelling the job` | a signal stopped the command while the job was busy |

The agent line passes through `tools.printable`, so it is one line without control characters.

## Security rules

- Every request needs the login cookie, except `GET /help.html` and `GET /static/style.css`. The token is random for
  each server start and goes into the cookie through a redirect.
- The README gives two reasons for the gate. The port of a compute node is open to the other users of the cluster.
  In docker, the agent's Codex container shares the docker network.
- The server listens on `127.0.0.1` by default. `start_slurm.sh` uses `0.0.0.0` so that the login node can reach it.
- The server speaks plain HTTP. The SSH forward encrypts the path from the laptop to the login node. The README says
  that the key travels unencrypted between the login node and the compute node.
- `webapp.json`, `.runner.json`, the key files, the uploaded calibration and `job.json` have mode 0600. Job folders,
  `J/video`, `J/logs`, `J/lidar`, the key folder and a new `~/.config/harpor` have mode 0700.
- `start_slurm.sh` sets the umask to 077, because `server.log` and `webapp.json` hold the token. The server's access
  log is off, so the log holds no request lines.
- The file route serves only the allowlist, inside the job folder, after every symbolic link. It never serves
  `job.json`, the input, the session folder or a file that holds the key.
- The key lives in memory, and on disk only in a 0600 file while a keyed stage runs. The messages leave out the key
  and the provider's error text.
- The routes parse every body by hand and give a 4xx answer with a reason to hostile input, never a 500. The limits
  cover the upload size, the calibration size, the name length and the length of a part reason.

## Tests

| Test file | What it verifies |
|---|---|
| `tests/test_webapp_server.py` | the token gate, uploads, every job route, the allowlist, the event stream, preview ranges, hostile bodies, `webapp.json` and SIGTERM, the Slurm scripts, and the page's script |
| `tests/test_webapp_jobs.py` | stage commands, done, guard and skip, key rules and key files, parts and LiDAR settings, `create_job`, progress, the 360 video warning, resume, cancel, restart, `.runner.json`, packaging and fake builds |
| `tests/test_webapp_run.py` | whole runs, bad arguments, each stop and its next command, resume answers, kept settings, key files, hard links and copies, the key folder, the holder, signals and `nohup` |
| `tests/test_webapp_turntable.py` | the upright matrix and GLB rules, the container binds, the render with the fake Blender, the Blender script on stand-ins for `bpy`, render failures, the encode and the progress thread |

The tests need no GPU. The `fake_stages` fixture of `tests/conftest.py` puts `fake_steps.command` in place of
`steps.command`. It also accepts every well-formed key without a request (`fake_steps.ask_provider`).
`tests/fake_launch.py` does the same for a test that starts the server or the terminal command as a separate process.
The module name stays on its command line, where `holder_alive` looks for `harpor.webapp`.

`tests/fake_steps.py` holds a stand-in for each stage, which writes the files that the real stage writes. Its scene
is a box of 30 × 20 × 20 cm on a floor, filmed by a camera that circles it. Real code runs wherever it needs no GPU:
`topics`, `frames`, `extract`, `prep`, `lidar`, `select`, `align`, `estimate`, `turntable` and `package`. The real
estimate stage gets a fixed answer in place of the model. The 360 video uses the fake Blender, whose frames show the
outline of the GLB, and the MP4 is a real H.264 file. The stand-ins of the keyed stages verify the key file's mode
and its first line, and never print the key.
