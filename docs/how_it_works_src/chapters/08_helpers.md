# The agent's helper commands and Blender scripts

The agent of Stage B edits a Blender scene. The agent does not export, review or hand off that scene by itself. The agent calls helper commands for these steps. This chapter describes the nine helpers and the path of a helper call from the agent's container to the host. The chapter also describes the files and events that the helpers write and the Blender scripts that they run. The session, its rounds and the choice of the deliverable belong to the chapter "Stage B: the agent session".

Four helpers work in every session: `export_glb`, `review`, `checkpoint` and `finish`. Five more helpers work only in the articulation mode: `set_joint`, `add_part`, `move_faces`, `review_articulation` and `simulate`. In a refinement, an articulation helper exits with `NAME works only in the articulation mode`. All nine helpers run on the host, outside the agent's container.

Paths in this chapter are relative to the agent session folder S, except paths that start with `/work` or with `J/`, the job folder. The controller mounts `S/work` as `/work` in the agent's container. The folder `S/control` belongs to the host alone. Coordinates are in frame W, the OpenCV camera frame of input view 0, with x right, y down and z forward. Blender's world coordinates equal W. The reason is that Blender's stock GL Transmission Format (glTF) importer maps glTF axes onto W (see the chapter "Coordinate frames and shared helpers").

| Helper | Mode | Purpose | Blender script | Budget |
|---|---|---|---|---|
| `export_glb` | all | Export the saved scene to a binary glTF file and import it again | `export_glb.py` | off the clock |
| `review` | all | Export, then render the original and the candidate | `review.py` | export off, render on |
| `checkpoint` | all | Keep a read-only copy of a reviewed file | none | on the clock |
| `finish` | all | Hand off a reviewed file and end the round | none | on the clock |
| `set_joint` | articulation | Set or remove the joint of one part | `set_joint.py` | on the clock |
| `add_part` | articulation | Cut a missing part out of a part object | `add_part.py` | on the clock |
| `move_faces` | articulation | Move faces from one part object to another | `move_faces.py` | on the clock |
| `review_articulation` | articulation | Export, move the joints, test penetration, render | `review_articulation.py` | export off, rest on |
| `simulate` | articulation | Export and run the host check | none | off the clock |

A **binary glTF file (GLB)** holds a whole scene in one file. The agent's scene is `S/work/candidate.blend`. The helpers export that scene to GLB files, and the controller delivers one of them.

## How a helper call travels

### The client inside the container

The agent's container sees the repository folder `harpor/agent/bin` read-only at `/opt/harpor-agent/bin`. The controller sets `PREPEND_PATH=/opt/harpor-agent/bin`, which Apptainer uses to put that folder first on the container's `PATH`. The folder holds one shell script per helper, each with mode 0755. Every script runs the client with its own name as the first argument:

```sh
#!/bin/sh
exec python3 "$(dirname "$0")/harpor_tool.py" export_glb "$@"
```

The client `harpor_tool.py` uses only the Python standard library, because the client runs on the container's system `python3`. The client connects to the Unix socket in `HARPOR_TOOL_SOCKET`. The default, and the value that the controller sets, is `/opt/harpor-agent/sock/tools.sock`. The client sends one JSON line, `{"argv": [...]}`, with the helper's name and its arguments. Then the client reads the reply in chunks of 65,536 bytes until the server closes the connection.

The reply is one JSON object, `{"output": text, "code": exit code}`. The client writes the output to its standard output and exits with the code. A missing socket, a reply that does not parse or a reply without its keys gives this message and exit code 1:

```
the helper commands are not available (<error>); the session may have ended
```

### The tool server

The controller runs a tool server (`ToolServer` in `harpor/agent/server.py`) on the host for each agent process. The socket file `tools.sock` lives in a temporary folder `harpor-*`, which `tempfile.mkdtemp` makes. The controller binds that folder read-only at `/opt/harpor-agent/sock`. The folder has a short path, because a Unix socket path holds at most 107 bytes. In a session with rounds, each round has a tool server of its own.

The server handles one connection at a time, so two helpers never run together. The server reads one request line of at most 524,288 bytes (2 × 64 × 4,096). The function `parse_request` accepts a list of 1 to 64 strings, each of at most 4,096 characters. The first string must name one of the nine helpers. A bad request gets exit code 2 and a message such as `argv must be a list of 1 to 64 strings` or `unknown command 'rm'; use one of ...`. The longest real command line, `add_part` with six planes, a seed and a source, has 51 strings.

For a good request, `ToolServer.run` starts the helper as a new process on the host:

```
<controller's python> -m harpor.agent.tools <helper> <arguments>
```

The helper process runs in the repository folder, with standard input from `/dev/null` and standard error merged into standard output. The process gets a process group of its own. The server passes its own environment and sets five more variables:

| Variable | Value |
|---|---|
| `PYTHONPATH` | the repository folder |
| `PYTHONSAFEPATH` | `1` |
| `HARPOR_WORK` | `S/work` |
| `HARPOR_CONTROL` | `S/control` |
| `HARPOR_BLENDER` | the Blender command, joined like a shell line |

The helper runs from the repository and not from the work folder. The reason is that `python -m` puts its starting folder first on `sys.path`. Without that rule, a `json.py` or a `harpor/` package that the agent writes into `/work` runs on the host. `PYTHONSAFEPATH=1` keeps the starting folder off `sys.path` as well.

The server cuts the output to 16,384 characters. A helper that a signal kills reports exit code 1. When the client is gone before the reply, the server drops the reply without an error. The helper still runs to its end, and its events and files stay.

`ToolServer.stop` ends the service at the end of a round or on Cancel. The server then refuses new requests with `the session has ended` and exit code 1. The server sends SIGTERM to a running helper, waits up to 3 s (`TERM_GRACE_S`) and then sends SIGKILL to the helper's process group. Last, the server closes and removes the socket. The controller stops the server before it picks the deliverable.

### The helper process on the host

The module `harpor/agent/tools.py` holds the nine helpers. Its `main` function parses the command line with `argparse`, with the program name `harpor-tools`. The function reads three environment variables:

- `HARPOR_WORK`, default `/work`: the work folder.
- `HARPOR_CONTROL`, default the folder `control` next to the work folder: the control folder.
- `HARPOR_BLENDER`, default `blender`: the Blender command, split like a shell line.

`main` resolves both folder paths, because the Blender container binds the resolved folders and has no path through a symlink. A session root under a symlink, such as a home folder link to a scratch file system, therefore still works.

Under `-m`, the file `tools.py` runs as `__main__`, which is a second copy of the module. The `__main__` block imports `harpor.agent.tools` under its real name and runs `main` from that copy. The block also installs `_on_sigterm` from that copy as the SIGTERM handler. The reason is that `harpor.agent.validate` starts MuJoCo through `tools._run`, and the handler must see those children as well as Blender. On SIGTERM, `_on_sigterm` sends SIGKILL to the process group of every running child and exits with code 143.

### The control folder and the events file

The folder `S/control` belongs to the host, and no agent container mounts it. The helpers keep their records there:

| File or folder | Content |
|---|---|
| `events.jsonl` | one JSON object per line, appended by `tools.log_event` |
| `budget.json` | the clock record, `{started_at, budget_s}` |
| `manifest.json` | the controller's copy of `input/manifest.json`, with the session's `mode` |
| `parts.json` | in articulation, the host's copy of the parts record |
| `exports/` | the host's copy of every export and its report |
| `staging/` | the one folder of `control/` that the helpers' Blender can write |

Every event has `time`, in Unix seconds, and `event`, its name. The other fields depend on the event:

| Event | Writer | Other fields |
|---|---|---|
| `export_started` | `export_glb` | `export`, the number N |
| `export_done` | `export_glb` | `export`, `seconds`, `ok`, `glb`, `blend_sha256`, `glb_sha256` |
| `review` | `review` | `receipt`, `glb`, `sha256` |
| `checkpoint` | `checkpoint` | `glb`, `sha256`, `defect`, `receipt` |
| `finish` | `finish` | `receipt`, `verdict`, `reason`, `limitations`, `glb`, `sha256` |
| `joint` | `set_joint` | `child`, `action`, `ok`, then `why`, or `joint`, `joints`, `blend_sha256` |
| `part` | `add_part` | `name`, `source`, `requirement`, `selection`, `ok`, then `why`, or `faces`, `pieces`, `share_of_object`, `blend_sha256` |
| `faces_moved` | `move_faces` | `source`, `target`, `selection`, `ok`, then `why`, or `faces`, `share_of_source`, `blend_sha256` |
| `review_articulation` | `review_articulation` | `receipt`, `glb`, `sha256`, `joints` |
| `simulate_started` | `simulate` | `simulate`, the number N, and `glb` |
| `simulate_done` | `simulate` | `simulate`, `seconds`, `ok`, `glb`, and with a report `sha256`, `outcome`, `scope` |
| `round_start` | the controller | `round`, `kind` |

One line of `events.jsonl` looks like this:

```json
{"time": 1796124930.4, "event": "export_done", "export": 3, "seconds": 41.7, "ok": true,
 "glb": "exports/003.glb", "blend_sha256": "9f2c...", "glb_sha256": "41ab..."}
```

Paths in events and in the helpers' output are relative to the work folder. These paths therefore read the same on the host and in the container.

`read_events` reads the whole file and skips the lines that do not parse into a JSON object. A missing file gives no events. A file that exists but fails to open raises an error, so a failed read never looks like an empty log.

A session with rounds keeps one events file. `round_events` returns only the events after the last `round_start` event, which the controller writes when a round begins. The round's deadline, its `finish` and its deliverable come from these events. File numbers, the export cache and the receipts use all events of the session. A receipt from an earlier round therefore stays valid while its GLB is intact. `round_info` returns the `round` and `kind` of the last `round_start`, or nothing in a session without rounds.

### Why the agent cannot forge events

The agent can write only `/work`, and the agent never sees `S/control`. The agent therefore cannot append to `events.jsonl` or change `budget.json`. The controller computes the deadline from these two files and never reads the agent's view `run_budget.json`. A test writes a forged `export_done` line into the work folder, and the deadline does not move. The controller delivers only a GLB that an event names, and only while that GLB still has the hash in the event. The controller never delivers a `finish.json`, a receipt or a GLB that the agent writes by hand.

The hashes are Secure Hash Algorithm 256 (SHA-256) digests, written as 64 hexadecimal digits. The keys `sha256`, `glb_sha256` and `blend_sha256` hold them.

### Safe file access in the work folder

The helpers run on the host, but they act on a folder that the agent controls. The agent can replace a file or a folder with a symlink at any moment, also while a helper waits for Blender. The helpers therefore never follow a link in the work folder:

- `read_file` opens a file with `O_NOFOLLOW` and `O_NONBLOCK` and reads only a regular file. The function refuses a link, a named pipe, a device and a file over its limit, by default 2 gibibytes (GiB, `MAX_READ_BYTES`).
- `open_new` creates a file with `O_EXCL` and `O_NOFOLLOW`. Anything at that name, a link included, makes the call fail.
- `real_dir` makes a folder in the work folder when the folder is missing. The function exits with `NAME/ must be a folder, not a link or a file` when the name is a link or a file.
- `folder` opens a real folder as a descriptor, without following a link. A helper writes the files that follow an export or a render through such a descriptor.
- `new_folder` makes a new subfolder through the descriptor of its parent and opens it. The function exits with `NAME/SUB already exists; remove it and run COMMAND again` when the subfolder exists.
- `put` writes data under a new name `.NAME.<12 hexadecimal digits>` and moves that file over `NAME` with `os.replace`. `put` replaces a file or link at `NAME` and never writes through it.
- `in_work` maps a path that the agent gives to the host. The function takes `/work/...` or a path relative to the work folder, resolves links and exits with `PATH is outside /work` when the result leaves the work folder.

The host also stores some agent text: the reason and limitations of `finish` and the defect of `checkpoint`. The function `printable` turns such text into one line of printable characters. Tabs, line breaks and other white space become one space. The function drops every character that `str.isprintable` refuses: control characters, the escape character, format characters such as bidirectional overrides, surrogates, private-use and unassigned code points. No terminal control sequence survives, but letters of any script stay.

### The Blender command line

The function `blender_argv` builds every Blender command of the helpers:

```
$HARPOR_BLENDER -b --factory-startup [--disable-autoexec FILE.blend] \
    --python-exit-code 1 --python harpor/agent/blender/SCRIPT.py -- ARGUMENTS
```

The flag `-b` runs Blender without a window, and `--factory-startup` ignores user settings. A helper that opens the agent's `.blend` adds `--disable-autoexec`, because the agent writes that file and the scripts stored in that file must not run. The flag `--python-exit-code 1` comes before `--python`, because Blender applies the flag only to the scripts that follow it. A script that raises an error then makes Blender exit with code 1.

In a real session, `HARPOR_BLENDER` names a second container, which `controller.blender_command` builds. That container sees the work folder at its host path and at `/work`. The container also sees `control/staging/` read-write, `control/exports/` read-only and the Blender scripts read-only (see the chapter "Stage B: the agent session"). The work folder appears at its host path, so helper arguments need no mapping. The work folder also appears at `/work`, so the paths that the agent stores in its `.blend` still resolve. The container does not see `S/original.glb`.

The function `_run` starts each command in a new process group and waits up to the helper's timeout. On a timeout, `_run` kills the whole group, because Blender can run inside Apptainer. `run_ok` returns true only for exit code 0. A timeout, or a command that does not start, writes its error into the log and returns false.

### Output and exit codes

Each helper prints about 20 lines at most and writes its details to files in the work folder. A failed helper prints its message and exits with code 1. Every helper but `finish` ends its output with one more line, also when the helper fails:

```
time left: N s of the B s budget
```

N is the time left before the round's deadline, in whole seconds. B is the round's budget. A usage error of `argparse` exits with code 2 and no time-left line, and so does an exit on SIGTERM. When a failed helper cannot compute the time left, the helper prints its own message alone.

### Planning rounds

In a planning round, of kind `replan`, every helper refuses to run. `main` reads the kind with `round_info` before it runs any helper. The message starts with `NAME refused: this is a planning round, in which no helper runs`. The message then asks the agent to write `/work/plan.md` and stop. A planning round therefore makes no export, no receipt and no off-clock time. The refusal of every helper but `finish` still ends with the time-left line.

## The time budget and the deadline

The controller starts the clock right before it starts the agent process. The controller calls `tools.start_budget`, which writes `control/budget.json` with `started_at` and `budget_s`. The same call writes the agent's view, `work/run_budget.json`. The budget is the round's budget. Examples are 900 s for a refinement build, 1,500 s for an articulation build in the web app and 450 s for a repair. The chapter "Stage B: the agent session" lists the budgets.

`write_budget` writes the agent's view with these keys:

| Key | Meaning |
|---|---|
| `budget_s` | the round's budget in seconds |
| `started_at`, `started_at_iso` | the start, in Unix seconds and as text |
| `deadline`, `deadline_iso` | `started_at + budget_s + excluded_s` |
| `excluded_s` | the round's off-clock seconds, at most 600 |
| `exports` | `{export, seconds}` of each finished export of the round |
| `export_timeout_s` | 180 |
| `simulations` | `{simulate, seconds}` of each finished `simulate` check of the round |
| `simulate_timeout_s` | 270 |
| `max_excluded_s` | 600 |
| `round`, `kind` | only in a session with rounds |

The text times use the International Organization for Standardization (ISO) 8601 form in Coordinated Universal Time (UTC), to the second. `write_budget` writes the file under a temporary name and moves it into place, so a reader never sees half a file.

Two kinds of run are **off the clock**: each moves the deadline by its duration. The two kinds are an export and the host check that `simulate` runs, listed in `OFF_CLOCK`. Each run writes a `<kind>_started` event before it begins and a `<kind>_done` event when it ends, also on failure. The `_done` event carries `seconds`, the run's duration capped at its kind's limit. The limit is 180 s for an export (`EXPORT_TIMEOUT_S`) and 270 s for a host check (`SIMULATE_TIMEOUT_S`).

The sum of the round's off-clock seconds moves the deadline, up to 600 s in total (`MAX_EXCLUDED_S`). Exports and host checks share this cap. A session in rounds has the 600 s once per round, because each round counts only its own events.

`_extend_budget` rewrites `run_budget.json` from `control/budget.json` and the round's events, never from the agent's view. `time_left` calls `_extend_budget` and returns the seconds left, at least 0, with the budget. An edit of `run_budget.json` by the agent therefore changes nothing, and the next helper call rewrites the file.

The controller's watchdog computes its own deadline with `controller.deadline`. That function applies the same caps. It also counts the newest off-clock run while that run has no `_done` event. The tool server runs one request at a time, so only the newest run can be in progress. The clock therefore pauses during an export or a host check. The agent's view counts only finished runs, so the view catches up when the run ends.

A test gives an example. The events hold two finished exports of 2 s and 500 s and one unfinished export that started 10 s earlier. The excluded time is 2 + 180 + 10 = 192 s, because the 500 s export counts as 180 s.

The render of `review` and `review_articulation`, the penetration test and every run of `set_joint`, `add_part` and `move_faces` count against the budget.

## export_glb

### Syntax

```
export_glb [--blend PATH]
```

The flag `--blend` names a `.blend` inside `/work`. The default is `/work/candidate.blend`. The other exporting helpers always export `candidate.blend`.

### What it verifies

1. `exports/` must be a real folder (`real_dir`).
2. The `.blend` path must stay inside the work folder (`in_work`).
3. The `.blend` must be a regular file. Its hash becomes `blend_sha256`. Otherwise the helper exits with `PATH is missing or not a regular file; save the scene first`.

### The export cache

Before it starts Blender, the helper reads the newest `export_done` event of the session. When that export succeeded and its `blend_sha256` equals the hash of the `.blend` now, the scene is unchanged. The helper then hashes both copies of that export. The **host's copy** is `control/exports/NNN.glb`, the bytes that Blender writes. The **agent's copy** is `work/exports/NNN.glb`.

When both copies match the logged `glb_sha256`, the helper returns that export without Blender, with the report of the host's copy. A cached export writes no event and takes no time off the clock. A missing or changed copy makes the helper run a new export.

### Steps of a new export

1. The export number N is the number of `export_started` events of the session plus 1. The names use three digits, such as `003.glb`.
2. The helper makes `control/staging/` and `control/exports/` when they are missing.
3. The helper logs `export_started` with `export` set to N.
4. The helper removes any file at the staged names `control/staging/NNN.glb` and `NNN.json`. An earlier Blender run can leave such a file there, when that run writes through a link in the work folder.
5. The helper creates the log `work/exports/NNN.log` exclusively, through a descriptor of `work/exports/`.
6. The helper runs Blender on `export_glb.py` with the `.blend` and the two staged paths, for at most 180 s.
7. When Blender exits with code 0, the helper reads the staged GLB and the staged report once. The report can hold at most 1 mebibyte (MiB). The helper hashes the GLB and parses the report.
8. The helper moves both staged files into `control/exports/` with `os.replace`. No Blender run happens between the read and the move.
9. The helper gives the agent its copies (`give`): the GLB at `work/exports/NNN.glb` and the report at `work/exports/NNN.json`. Both go through one descriptor of `work/exports/`, opened at that moment, with `put`.
10. In every case, the helper logs `export_done` and rewrites `run_budget.json`.

In `export_done`, `seconds` is the duration, capped at 180 s. `ok` is true only when the agent has its copies. `glb_sha256` is the hash of the bytes that Blender writes, or null after a failure.

The order of these steps matters, because the agent stays alive during the export. Blender writes only into `control/staging/`, which the agent cannot see. The host hashes the bytes before the agent gets any copy. `export_done` therefore logs the hash of Blender's bytes, whatever the agent does in `work/exports/` meanwhile. No later Blender run can change the host's copies, because Blender sees `control/exports/` read-only.

One known limit remains. Blender opens the `.blend` after the host hashes it, so the agent can swap the file in between. The `.blend` stays in the work folder, because Blender resolves the agent's relative `//` paths against its folder. Such a swap only makes the agent's own export cache stale. The bytes of the export are still Blender's.

### Output

```
exports/003.glb (new)
sha256 <hash of the host's copy>
meshes 2, materials 3, images 2, triangles 41250
nodes 2: body, lid; joints 1
deadline <ISO time> (unix <seconds>), excluded 12.4 s
warning: a mesh has no material
time left: 803 s of the 900 s budget
```

The first line says `(cached, scene unchanged)` for a cached export. The `nodes` line appears only in the articulation mode, when the report has node names. That line lists at most 10 mesh node names, then `...`, and the number of joints. At most 5 warnings follow.

### Errors

A failed export exits with `export NNN failed after X.X s; see exports/NNN.log`. When a read, a move or a write fails, the error follows in parentheses. A launch failure, such as a missing Blender, goes into `NNN.log` and gives `ok` false with a duration near zero. A folder that the agent swaps for a link during the run fails the export, because the descriptor cannot open the link. A file or link that the agent puts at `exports/NNN.glb` or `NNN.json` does not fail the export, because `put` replaces it.

## review

### Syntax

```
review [--clay] [--tint LINK ...] [--detail X Y Z R DX DY DZ ...]
```

| Flag | Values | Meaning |
|---|---|---|
| `--clay` | none | an opaque gray material on every surface |
| `--tint LINK` | an object name, up to 4 times | that mesh object of the candidate in one plain color |
| `--detail` | 7 numbers, up to 4 times | a close-up camera on the sphere at X Y Z with radius R, looking along DX DY DZ, in W |

### What it verifies before the export

- `check_detail` takes at most 4 detail views (`MAX_DETAIL_VIEWS`). Each view needs 7 finite numbers, a radius above 0 and a direction that is not zero.
- `check_tint` drops repeated names. The function refuses `--tint` together with `--clay`, and more than 4 names (`MAX_TINTS`).
- `reviews/` must be a real folder. The helper tests the folder before the export, so a link there costs no export.

The messages are `N detail views given; at most 4 are allowed`, `bad detail view [...]: give X Y Z RADIUS DX DY DZ with RADIUS > 0 and a nonzero direction`, `--tint and --clay do not go together: clay gives every surface the same gray` and `N links to tint; at most 4 are allowed`.

### Steps

1. The helper exports `candidate.blend` with `export_glb`, or takes the cached export. The export runs off the clock.
2. The helper hashes the host's copy of the export. The receipt and the render use that copy, which the agent cannot change.
3. The helper names the receipt. A **receipt** is `rNNN-` plus the first 12 hexadecimal digits of the hash. NNN is the number of `review` events of the session plus 1.
4. The helper makes the receipt folder `reviews/<receipt>/` through a descriptor (`new_folder`).
5. The helper writes `args.json` in that folder. The keys are `root` (the work folder), `out` (the receipt folder), `clay`, `views` (from the manifest), `candidate` (the host's copy), `original`, `detail` and `tint`.
6. The helper runs Blender on `review.py` with `args.json`, for at most 300 s (`REVIEW_TIMEOUT_S`). The log goes to `blender.log` in the receipt folder.
7. With Light Detection and Ranging (LiDAR) evidence, the helper adds the LiDAR files (see below).
8. The helper writes `receipt.json` and logs the `review` event with `receipt`, `glb` and `sha256`.

The render runs on the clock. The original in the render comes from `work/original/original.glb`, a copy that the agent can write. The Blender container cannot see `S/original.glb`. The receipt's hash covers only the candidate. The export and the render take minutes, and the agent can swap `reviews/` for a link meanwhile. Every file of the receipt folder therefore goes through the folder's descriptor.

### The receipt record

| Key | Content |
|---|---|
| `receipt` | the receipt, such as `r002-0123456789ab` |
| `glb` | the agent's copy, such as `exports/002.glb` |
| `sha256` | the hash of the host's copy |
| `clay`, `tint` | the render options |
| `cached` | true when the export came from the cache |
| `sheet` | `reviews/<receipt>/sheet.png` |
| `review` | `reviews/<receipt>/review.json` |
| `time` | Unix seconds |
| `lidar` | the LiDAR summary lines, empty without LiDAR evidence |

The host never reads `receipt.json`. `checkpoint` and `finish` look up a receipt in the events instead.

### LiDAR evidence

A session can hold measured LiDAR returns, in the mode `inspect` or `sculpt`. Then `review` also scores the host's copy against the fitting returns, through `lidar_geometry.review_outputs`. The scorer's files `lidar.json` and `lidar_viewNN.png` go into the receipt folder, through its descriptor. A scorer failure gives one line, and the review still works.

`lidar.json` also records the hash of the `.blend` that the export comes from, taken from the newest `export_done` of that GLB. The helper `lidar_sculpt` later compares that hash with the scene. The scoring itself belongs to the chapter "Host checks, the judge and LiDAR geometry".

### Output

```
receipt r002-0123456789ab
candidate exports/002.glb (new export)
sheet reviews/r002-0123456789ab/sheet.png
details reviews/r002-0123456789ab/review.json
```

A fifth line gives the box evidence. The line starts with `evidence, not proof:`, then gives the center shift as a share of the original's box diagonal and the three extent ratios. The next line lists the candidate's mask intersection over union (IoU) per input view, at most 12 views, such as `candidate mask IoU: view00 0.94, view01 0.91`. With LiDAR evidence, at most 8 region lines follow, and one line names `lidar.json` and `lidar_viewNN.png`. The time-left line ends the output.

### Errors

A failed render gives `review render failed; see reviews/<receipt>/blender.log`. A receipt folder that exists stops the review with `reviews/<receipt> already exists; remove it and run review again`. A link at `reviews/` gives `reviews/ must be a folder, not a link or a file`. The errors of `export_glb` also apply.

## The review sheet

`review.py` renders the original and the candidate with the same cameras and lights. The shared render code is in `render_common.py`, and the crop arithmetic is in `crop.py`. `review.py` puts its own folder first on `sys.path` and imports both modules.

### Render settings and lights

`render_common.setup` prepares the scene:

- The function loads the factory settings with an empty scene.
- It selects the Cycles engine on the GPU, with OptiX on every device.
- It sets 32 samples, seed 0 and denoising.
- It sets a transparent film, 100% resolution and the view transform `Standard`.
- It sets a world of gray 0.5 in each color channel, which lights the scene from every side.
- It adds one sun lamp of strength 3.0. The light travels along (0.3, 1.0, 0.6) in W: down, away from view 0's camera and slightly to the right.
- It adds one camera, which each view moves.

With `--clay`, a material named `clay` overrides every material of the view layer. The material is a Principled bidirectional scattering distribution function (BSDF) with a gray base color of 0.6 and alpha 1. Every surface then renders opaque gray.

### Camera placement

`place_camera` turns an OpenCV camera into Blender's camera. Its inputs are the intrinsic matrix K, the world-to-camera matrix `w2c`, the image size and the clip range:

- The render size is the image's width and height.
- The camera matrix is `inverse(w2c) × diag(1, -1, -1, 1)`. The diagonal matrix turns OpenCV's camera axes (y down, looking along +z) into Blender's camera axes (y up, looking along -z).
- The sensor fits horizontally with a width of 36 mm. The focal length is fx × 36 / width, in millimeters.
- `shift_x` is -(cx - (width - 1)/2) / width, and `shift_y` is (cy - (height - 1)/2) / width.
- The clip range runs from 0.001 D to 1000 D, where D is the diagonal of the box of all rendered meshes.

The function assumes fx = fy, with pixel centers at integer coordinates, as in the manifest. The orbit and detail cameras come from `look_at(eye, target)`. The forward axis z points from the eye to the target. The right axis x is (0, 1, 0) × z, normalized, or +x of W when the view looks along y. The image's down axis is z × x, which points toward +y of W.

### Input-view rows and their crops

Each input view of the manifest gives one row, named `view00`, `view01` and so on. `render_common.input_camera` prepares the view in five steps:

1. The function loads the photo and resamples it to the view's width and height. It loads the mask, when the view has one, and keeps the pixels whose red channel exceeds 0.5.
2. `crop.project` projects the vertices of every rendered mesh into the view. The function drops points behind the camera, with a depth of at most 1e-9.
3. `crop.crop_window` takes the box of the mask and the box of the projected points and joins them. It grows the union by 8% of its long side on every side, or more when the short side stays under 32 px. It clips the window to the image.
4. `crop.crop_camera` scales the window to 768 px on its long side (`INPUT_LONG`). With s = 768 / long side, fx and fy grow by s, and cx becomes (cx - u0 + 0.5) s - 0.5. The same rule moves cy with v0.
5. `input_camera` cuts the photo and the mask to the window and resamples them to the new size.

The window is `(u0, v0, u1, v1)` in pixels, with exclusive ends. The box of the projected points takes the pixel nearest each extreme point. An empty mask with no points, or an empty window, gives the whole image. The view's record keeps `crop` and `scale`.

The renderer hides every asset but one and renders the original and the candidate in turn. A row holds four panels: the photo, the original, the candidate and an overlay. The renders sit on white. The overlay blends the candidate's render into the photo with half the render's alpha. When the view has a mask, the silhouette of each render (alpha above 0.5) gives `iou_original` and `iou_candidate` against the mask.

### Orbit views

Six orbit views follow, named `orbit0` to `orbit5`. Their azimuths are 0°, 60°, 120°, 180°, 240° and 300°, with azimuth 0 on the front, the side of view 0. Each view looks 25° down at the center of the box of all meshes, where up is -y of W. The image is 512 px square (`PANEL`), with a field of view (FOV) of 40°. The focal length is 256 / tan 20°, about 703.4 px, and the principal point is (255.5, 255.5).

The camera stands 0.55 D / sin 20°, about 1.61 D, from the center. At azimuth a, the eye is at center + r × (cos 25° sin a, -sin 25°, -cos 25° cos a) in W. The minus signs put the eye above the object and on view 0's side.

### Detail views

Each `--detail X Y Z R DX DY DZ` gives one view, named `detail0` to `detail3`. The image is 512 px square with a FOV of 30°, so the focal length is 256 / tan 15°, about 955.4 px. The eye stands at 1.1 R / sin 15°, about 4.25 R, from the center, against the given direction. The camera looks along the direction at the center, so the sphere of radius R fits in the view with a margin of about 10%.

Orbit and detail rows hold two panels, the original and the candidate, and no photo.

### Tints

Each `--tint` name gets one material color, in the order of the flags:

| Order | Color | Red, green, blue |
|---|---|---|
| 1 | orange | 1.0, 0.3, 0.0 |
| 2 | blue | 0.0, 0.45, 1.0 |
| 3 | green | 0.1, 0.75, 0.2 |
| 4 | magenta | 0.9, 0.1, 0.7 |

For the k-th name, `review.py` makes a material `__harpor_tint_k` with that base color. The script finds every mesh object of the candidate whose name equals the link after removal of a `.NNN` suffix. The suffix matters, because the original comes in first, and Blender names a second object of the same name `NAME.001`. The script copies a mesh that other objects share before it changes that mesh. The object's mesh then loses its materials and gets only the tint material. The original never gets a tint.

### Sheet layout and size

`write_sheet` packs the rows into `sheet.png`:

- The number of columns is the largest panel count of a row with a photo. Without such a row, the number is twice the panel count of the first row.
- Consecutive rows without a photo share one sheet row while their panels fit in the columns.
- Each panel is 512 px wide. A row's height follows the shape of its first panel. The function resamples each panel to the nearest pixel, and empty space is white.
- The stacked rows shrink by the factor `k = min(1, 2048 / L, sqrt(2560000 / P))`, with L the longest side and P the pixel count.

The sheet is therefore at most 2,048 px on its longest side (`SHEET_MAX_SIDE`) and at most 2,560,000 pixels (`SHEET_MAX_PIXELS`, 2500 × 32 × 32). In a review, a photo row has four panels, so the sheet is four panels wide, and two orbit or detail views share one row.

The receipt folder also holds one Portable Network Graphics (PNG) file per view and asset, named `<view>_<asset>.png`. Examples are `view00_original.png`, `view00_candidate.png` and `orbit3_candidate.png`.

### review.json

| Key | Content |
|---|---|
| `clay`, `tint` | the options of the review |
| `views` | per view: `name` and the PNG name per asset, for input views also `crop`, `scale` and, with a mask, `iou_<asset>` |
| `bbox` | per asset: `min`, `max`, `center` and `extent` of its box in W |
| `center_shift` | the distance between the two box centers over the original's box diagonal |
| `extent_ratio` | the candidate's box extent over the original's, per axis |

The keys `center_shift` and `extent_ratio` appear only when both assets take part.

### The previews of the original

Before the clock starts, `controller.make_previews` runs `review.py` with `candidate` null and no detail views. The output goes to `work/original/previews/`: `viewNN_original.png`, `orbitN_original.png`, `sheet.png` and `review.json`. A photo row then holds the photo, the original and the overlay. The run has 300 s, and its log is `control/previews.log`. After the render, the controller builds the LiDAR baseline, which uses the crop windows, and deletes the `args.json` of the previews.

## checkpoint

### Syntax

```
checkpoint --receipt ID --defect TEXT
```

### Steps

1. `_receipt` looks up the receipt. The text must match `[ra]\d{3}-[0-9a-f]{12}` and name a `review` or `review_articulation` event of the session. Otherwise the helper exits with `unknown review receipt 'ID'`.
2. The helper reads the agent's copy that the event names, once. A missing file counts as empty. The hash of those bytes must equal the event's `sha256`, or the helper exits with `GLB changed after review ID`.
3. The helper writes those bytes to `checkpoints/NNN-<receipt>.glb`, with NNN the number of `checkpoint` events plus 1. The helper creates the file exclusively and gives it mode 0444. A file or link at that name stops the helper with `checkpoints/NNN-<receipt>.glb already exists`.
4. The helper writes `checkpoints/NNN-<receipt>.json` with `receipt`, `glb`, `sha256`, `status` set to `needs_review`, `defect` and `time`.
5. The helper logs `checkpoint` with `glb`, `sha256`, `defect` and `receipt`.

The receipt test reads the agent's copy, not the host's copy, because the controller delivers the agent's copy. The defect passes through `printable`. The output has two lines and the time left:

```
checkpoint checkpoints/001-r002-0123456789ab.glb (read-only, needs_review)
defect: <defect>
```

A round that ends without a valid `finish` delivers the newest valid checkpoint as `needs_review`, with its defect as the reason. The fallback order belongs to the chapter "Stage B: the agent session".

## finish

### Syntax

```
finish --receipt ID --verdict VERDICT --reason TEXT [--limitation TEXT ...]
```

| Mode | Verdicts |
|---|---|
| refinement | `complete`, `unchanged`, `needs_review` |
| articulation | `articulated`, `unchanged`, `needs_review` |

### Steps

1. The verdict must belong to the mode in `control/manifest.json`. Otherwise the helper exits with `unknown verdict 'X' for MODE; use one of A, B, C`.
2. `finish` takes at most 3 limitations (`MAX_LIMITATIONS`). A fourth gives `N limitations given; at most 3 are allowed`.
3. `_receipt` tests the receipt as for `checkpoint`.
4. The verdict `articulated` needs three things. The GLB must hold a joint, its joints must form a valid tree, and a `review_articulation` event must carry the same hash.
5. Every verdict but `unchanged` must keep the size of `S/original.glb`. `controller.check_size` compares the two boxes.
6. The helper writes `work/finish.json` and logs the `finish` event with every key but `time`.

The articulated tests in step 4 read the joints from the GLB's JSON chunk. Their messages are `GLB holds no joint; verdict articulated needs at least one (set_joint)`, `the joints of GLB are not a valid tree: <first problem>` and `GLB has no articulation review; run review_articulation and finish with its receipt`. The test compares hashes, so a receipt from `review` also works when `review_articulation` reviewed the same bytes.

For step 5, the helper writes the bytes into a temporary GLB in `control/` and calls `check_size`. That function refuses a GLB whose every side grows past 2 times the original's side, or shrinks below 0.5 times (`SIZE_RATIO`). Sides under 1% of the original's longest side do not count. A reason that starts with `wrong size` stops the hand-off with `GLB cannot be delivered: <reason>. A unit slip in Blender changes every side by the same factor; undo it`. A GLB whose size the function cannot measure passes here, and the controller's `check_glb` names its fault later. The reference is `S/original.glb`, because the agent can write `work/original/original.glb`.

`finish.json` holds these keys:

| Key | Content |
|---|---|
| `receipt`, `verdict` | as given |
| `reason` | one printable line |
| `limitations` | a list of printable lines |
| `glb` | the receipt's GLB, or `original/original.glb` for `unchanged` |
| `sha256` | the receipt's hash, or null for `unchanged` |
| `time` | Unix seconds |

The output is `finished: VERDICT, GLB`, then `sha256 <hash>` when the verdict is not `unchanged`. `finish` prints no time-left line. The surface comparison does not stop a hand-off, because its findings are report only. By default the controller stops the agent 3 s after the `finish` event (`finish_wait_s`). In a session with rounds, a `finish` ends only its own round.

## set_joint

### Syntax

```
set_joint --child NAME --parent NAME --type revolute|prismatic \
    --origin X Y Z --axis X Y Z --lower L --upper U
set_joint --child NAME --parent NAME|world --type fixed
set_joint --child NAME --remove
```

| Flag | Meaning |
|---|---|
| `--child` | the part, by the name of its object, required |
| `--parent` | the part that it moves against, or `world` for a fixed base |
| `--type` | `revolute`, `prismatic` or `fixed` |
| `--origin X Y Z` | a point on the axis, in W |
| `--axis X Y Z` | the unit direction of the axis, in W |
| `--lower`, `--upper` | radians for a hinge, meters for a slide |
| `--remove` | remove the joint of the child |

### What it verifies

The command-line tests in `_command` and `joint_spec` come first:

- `--remove` takes only `--child`. Without `--remove`, the helper needs `--parent` and `--type`.
- A fixed joint takes no origin, axis or range. The helper stores it as `{"version": 1, "frame": "W", "parent": P, "type": "fixed"}`.
- Only a fixed joint takes the parent `world`.
- A hinge or a slide needs `--origin`, `--axis`, `--lower` and `--upper`, all finite.
- The axis length must lie within 0.001 of 1 (`AXIS_TOLERANCE`). The helper then divides the axis by its length.
- The range must hold 0, with lower < upper, because the part as it is now is the pose 0.
- A revolute range reaches at most 2 pi each way.

The messages include `a revolute joint needs --upper`, `--axis must be a unit vector; its length is X` and `a revolute range is in radians, at most 2 pi each way`. The range message ends with `use type fixed for a part that cannot move`.

`set_joint` itself refuses a child named `world` (`"world" is the fixed base, not a part`) and a child that is its own parent. The helper needs a saved `candidate.blend`. None of these tests runs Blender or logs an event.

### Steps

1. The label NNN is the number of `joint` events of the session plus 1. The action is `set` or `remove`.
2. `set_joint/NNN.json` must not exist, and the helper creates the log `set_joint/NNN.log` exclusively.
3. The helper runs Blender on `set_joint.py` with `candidate.blend`, for at most 120 s (`SET_JOINT_TIMEOUT_S`). The arguments are the record path, the child and the joint as JSON text, or `null` to remove the joint.
4. The helper reads the record, at most 4 MiB. The record must hold `joints` as an object and `links` as a list, or the helper exits with `set_joint failed; see set_joint/NNN.log`. A record with `ok` false stops the helper with its `error`.
5. The helper validates the joints of the whole scene twice with `harpor.parts.joints.validate`: before and after the change. "Before" means the scene's joints with the child's previous joint put back.
6. When the change adds a problem, the helper undoes the change (see below).
7. Otherwise the helper writes `work/joints.json` and logs a `joint` event with `ok` true, `joint` (the joint or null), `joints` (their number) and `blend_sha256`.

Every failure after the argument tests also logs a `joint` event with `ok` false and the reason in `why`. The next label therefore moves on. The joint tests run on the host, because Blender in the agent's container has no trimesh and cannot import `harpor/parts`.

### The undo of a refused change

Problems from before the change do not block it. Only a problem that the change adds counts. A cycle counts as the same problem whichever link `validate` words it from, because `_problem_key` turns a cycle into its set of links.

For a change that adds a problem, the helper runs `set_joint.py` again with the child's previous value, under the label `NNN_undo`. The helper logs the failed `joint` event with the added problems as `why`. Then the helper exits with two lines. The first line is `refused: <first added problem>`, with `(and N more)` when there are more. The second line says `CHILD has no joint again` or `the joint of CHILD is back as it was`. When the undo fails, the second line asks the agent to remove the joint with `set_joint --child CHILD --remove`.

### joints.json

| Key | Content |
|---|---|
| `joints` | `{child: joint}` of the visible objects |
| `links` | the visible mesh objects, which the export makes its mesh nodes |
| `holders` | `{link: its nearest visible mesh ancestor}` |
| `problems` | the problems left, all from before this change |
| `root` | the one link without a parent, when the tree is valid |
| `fixed_base` | true when the root is fixed to `world` |
| `loose` | `{link without a joint: the link that it is welded to}` |

The keys `root`, `fixed_base` and `loose` appear only when the scene has joints and no problem. A **loose link** has no joint and is not the root. The physics export welds a loose link to its holder, or to the root when it has none (see the chapter "Articulated objects").

### Output

```
joint of lid set; candidate.blend holds 1 joint (all in joints.json)
root body (free base)
  lid > body: revolute, origin (0, -0.25, 0.5), axis (-1, 0, 0), range [0, 1.5] rad
time left: 1402 s of the 1500 s budget
```

The root line appears only for a valid tree. That line adds `welded without a joint:` with at most 6 pairs `link > holder`. At most 15 joint rows follow (`MAX_JOINT_ROWS`), then `... and N more`. A fixed joint's row shows only the child, the parent and the type. A slide's range is in `m`. A last line names the first problem left from before the change, when one remains.

## add_part

### Syntax

```
add_part --name RESERVE [--source OBJECT] --faces FILE
add_part --name RESERVE [--source OBJECT] --plane PX PY PZ NX NY NZ [--plane ...] \
    --seed X Y Z
```

`add_part` creates a part that the split did not find, by cutting its faces out of a part object. The parts stage gives such a part a **reserve**: the name of a link that the agent can create (see the chapter "Articulated objects").

### What it verifies

1. The session must be in the articulation mode.
2. The name must be a reserve. `reserves` reads the requirements of `control/parts.json` whose `status` is `not_found` and whose `reserve` is a string. Any other name gives `'NAME' is not a part to create`, which then lists the reserves or says that the split found every part of the list.
3. The source is `--source`, or the requirement's `parent` by default. Without a source, the helper exits with `give --source, the part object to cut from`. A source equal to the name gives `NAME cannot be cut from itself`.
4. `part_selection` tests the selection (see below).

None of these tests runs Blender or logs an event.

### The selection

The selection takes one of two forms, never both:

- `--faces FILE`: a NumPy `.npy` file inside `/work` with polygon indices of the source, as the saved scene holds them, or one boolean per polygon. The file must be a regular file of at most 64 MiB (`MAX_FACES_BYTES`). The event records its path relative to the work folder and its hash. The agent chooses the faces with its own code, so any shape works.
- `--plane PX PY PZ NX NY NZ`, 1 to 6 times (`MAX_PLANES`), with `--seed X Y Z`: each plane is a point and a normal that points to the part's side, in W. Each plane needs six finite numbers and a normal that is not zero. The seed is a point on the part, in W. The event records the planes and the seed as given.

The selection messages are:

- `give the faces of the part: --faces FILE, or --plane (1 to 6 times) with --seed`, for neither form or both.
- `--seed goes with --plane; a --faces file is the whole selection`.
- `FILE is outside /work`, for a path that leaves the work folder.
- `FILE is missing, not a regular file, or over 64 MB; save the polygon indices with numpy.save`.
- `N planes given; at most 6 are allowed`.
- `bad plane [...]`, followed by the expected form.
- `--plane needs --seed X Y Z: a point on the part, in W`.

### Steps

`add_part` and `move_faces` share the function `_cut_run`:

1. The function reads `candidate.blend`, or exits with `candidate.blend is missing or not a regular file; save the scene first`.
2. It makes `add_part/` a real folder. The label NNN is the number of `part` events of the session plus 1.
3. `add_part/NNN.json` must not exist.
4. Through a descriptor of `add_part/`, it writes the scene from before as `add_part/NNN_before.blend` and creates `add_part/NNN.log`, both exclusively.
5. It runs Blender on `add_part.py` with `candidate.blend`, for at most 180 s (`ADD_PART_TIMEOUT_S`). The arguments are the record path, the name, the source and the selection as JSON text.
6. It reads the record, at most 4 MiB. A record that is not an object with a `links` list gives `add_part failed; see add_part/NNN.log`. A record with `ok` false gives `refused: <error>`.

Every failure in steps 3 to 6 logs a `part` event with `ok` false and `why`. A success logs a `part` event with `ok` true, `faces` (the part's faces), `pieces`, `share_of_object` and `blend_sha256`. The selection in the event records which surface becomes the part. `add_part.py` saves the `.blend` only after a successful cut, so a failure leaves the scene as it was.

### Output

The first line names the new part, its source and its requirement, and ends with `candidate.blend is saved`. Then the output gives:

- The faces and cap faces of the part and of the rest of the source, with the closed holes and the open cut edges.
- The part's area in square meters, its share of the source's area and of all visible meshes' area, and its connected pieces.
- The part's box in W, as `min` and `max`.
- A warning when the part has more than one piece, because a part is usually one piece.
- At most 5 warnings of the script.
- A hint to view the part with `review --tint NAME` and to give it a joint with `set_joint`.
- The command that takes the cut back: `cp /work/add_part/NNN_before.blend /work/candidate.blend`.

## move_faces

### Syntax

```
move_faces --from HOLDER --to OWNER --faces FILE
move_faces --from HOLDER --to OWNER --plane PX PY PZ NX NY NZ [--plane ...] --seed X Y Z
```

`move_faces` repairs a split that puts surface into the wrong part. The helper moves the selected faces of the part object HOLDER to the part object OWNER. Any two links of the scene work, the base included. The selection is the same as for `add_part`, on HOLDER.

### What it verifies

The session must be in the articulation mode. The helper requires both flags. A call with the same object twice exits with `HOLDER cannot give faces to itself`. The selection goes through `part_selection`, with the same messages as for `add_part`.

### Steps

The run is `_cut_run` with the folder `move_faces/` and the event `faces_moved`. Blender runs `move_faces.py` with the arguments OUT.json, HOLDER, OWNER and the selection, for at most 180 s. The backup is `move_faces/NNN_before.blend`. A success logs `faces_moved` with `ok` true, `faces` (the moved faces), `share_of_source` and `blend_sha256`. The joints of both objects stay as they were.

### Output

```
6 faces moved from body (50.0% of its surface) to lid; candidate.blend is saved
body: 6 faces and 2 cap faces (0 cut edges left open), connected pieces 1
lid: 18 faces and 2 cap faces (0 cut edges left open), connected pieces 1
```

At most 5 warnings follow. The last line suggests `review --tint HOLDER --tint OWNER` and gives the copy command that takes the move back.

## review_articulation

### Syntax

```
review_articulation [--states K] [--clay]
```

K is the number of poses from the lower to the upper limit, from 2 to 5, with 3 by default (`STATES`, `MIN_STATES`, `MAX_STATES`).

### What it verifies

1. The session must be in the articulation mode, and K must lie in its range (`--states K: give 2 to 5`).
2. `reviews_articulation/` must be a real folder. The helper tests the folder before the export, so a link there costs no export.
3. After the export, `glb_joints` reads the joints from the host's copy. The bytes must start a binary glTF 2.0 file with a JSON chunk, and the nodes must not form a cycle. Otherwise the helper exits with `cannot read the joints of the GLB: <reason>`.
4. The GLB must hold a joint, the joints must form a valid tree, and at least one joint must be a hinge or a slide.

The messages for step 4 are `GLB holds no joint; set the joints with set_joint first, or run review when no part moves`, `the joints of GLB are not a valid tree: <first problem>` and `every joint is fixed, so nothing moves`. When no joint moves, `review` gives the receipt instead.

### Steps

1. The helper exports `candidate.blend`, or takes the cached export, off the clock.
2. The helper names the receipt `aNNN-<first 12 hexadecimal digits>`, with NNN the number of `review_articulation` events plus 1.
3. The helper makes `reviews_articulation/<receipt>/` through a descriptor.
4. The helper computes the poses of every state (see below).
5. The helper loads the link meshes from a temporary copy of the host's bytes in `control/` and runs the penetration test. Any error of this step becomes an `error` record, and the render still runs.
6. The helper writes `report.json` and `args.json`.
7. The helper runs Blender on `review_articulation.py` for at most 300 s, with the log in `blender.log`.
8. The helper writes `receipt.json` and logs `review_articulation` with `receipt`, `glb`, `sha256` and `joints`, the number of joints.

The poses and the penetration test run on the host. The poses, the test and the render all run on the clock. Blender in the agent's container has no trimesh, so the joint motions come from the host, and the script only places the parts.

### Joint states

`articulation_poses` builds K states, named `s0` to `s<K-1>`. At state k, t = k / (K - 1), and every joint moves together to lower + t × (upper - lower). A fixed joint gets the defaults of `harpor.parts.joints.full`: origin 0, axis +x, range [0, 0]. The state `s0` is the lower limit, which is the rest pose only for a joint whose lower limit is 0. With K = 5, a full-turn hinge moves in quarter turns.

`motions` turns the joint values into a 4 × 4 motion of every link in W. The root does not move. A jointed child takes its parent's motion times its own joint motion (`joint_transform`), so a chain of joints composes. A hinge turns about the axis line through its origin, and a slide shifts along its axis. A loose link takes the motion of its carrier (see below).

The host check uses `sweep_poses` instead. That function moves one joint through a list of values while every other joint stays at 0. The chapter "Host checks, the judge and LiDAR geometry" describes that search.

### Carriers

`carriers` decides which links move together. The **carrier** of a link is the link whose motion it shares:

- The root, and the child of a hinge or slide, carry themselves.
- The child of a fixed joint has the carrier of its parent.
- A loose link has the carrier of the link that it is welded to: its holder, or the root.

The **holder** of a link is its nearest ancestor node in the glTF tree that holds a mesh (`harpor.parts.joints.holders`). A tray that the agent parents to a drawer in Blender therefore moves with the drawer. Links that move alike but hang on different joints get different carriers.

### The penetration measure

`penetration` measures, for each hinge and slide and each state, how much of the moving surface lies inside another part:

1. The moving group of a joint is every link whose carrier is the joint's child.
2. The function samples 2,000 points on the surface of each link of the group (`SAMPLES`), with seed 0.
3. For each other link, the function moves the samples into that link's rest frame. Each mesh then builds its ray tree and its proximity tree once.
4. Trimesh's ray parity test (`contains_points`) decides which samples lie inside the other link. The rays run along `RAY` = (1.0, 0.0123, 0.0071), near +x.
5. For each inside sample, the depth is the distance to the other link's surface (`closest_point`).
6. A sample is deep when its depth exceeds that link's tolerance.

The rays run near an axis for speed. A ray along an axis meets few triangle boxes in the R-tree. The test then runs about 50 times faster than with trimesh's default diagonal ray.

The tolerance of a link is 0.005 of the object's diagonal (`DEPTH_TOLERANCE`), at most 0.25 of the link's thinnest extent (`THIN_TOLERANCE`). The diagonal is that of the box of all link meshes at rest. The value 0.005 leaves room for the cut faces, which touch at rest without penetration. The thin limit exists because a sample inside a thin link is at most half its thickness deep. The thinnest extent comes from the link's oriented bounding box (OBB). A flat link, whose box fails or has zero thickness, keeps the plain tolerance.

Each state of a joint records these values:

| Key | Content |
|---|---|
| `name` | the state, such as `s1` |
| `inside_share` | the share of the group's samples that are deep, rounded to 4 decimals |
| `max_depth` | the largest depth of a deep sample |
| `worst_other_link` | the link that holds the most deep samples, or null |
| `by_link` | per other link with an inside sample: `deep`, the deep samples, and `depth`, the largest depth of any inside sample |

The host check judges each other link on its own through `by_link` (see the chapter "Host checks, the judge and LiDAR geometry").

### Hole closing

The inside test needs closed meshes. `link_meshes` loads the GLB's primitives per mesh node with `harpor.physics.mjcf.load_s`, with the node transforms applied, in W. The function joins the primitives of each link into one mesh without textures. Trimesh merges coincident vertices, so a closed part becomes watertight. These meshes are copies for the test alone, and the GLB does not change.

`close_holes` then closes the small holes of each link mesh:

1. A boundary edge is an edge of exactly one face. Edges of three or more faces stay as they are.
2. A hole is a connected set of boundary edges.
3. A hole is small when the diagonal of its rim's box is at most 0.2 of the link mesh's box diagonal (`MAX_HOLE`).
4. A small hole gets a lid: one new vertex at the mean of the rim, and one triangle per rim edge.
5. Each lid triangle runs against its rim edge's direction in the old face, so the winding stays consistent.

The value of `MAX_HOLE` is the owner's choice of 2026-11-26. MV-SAM3D meshes can have small holes, such as a 28 cm hole in a 2.7 m dumpster. A real opening, such as a container's mouth, is larger. The link record's `holes_closed` counts the lids.

### report.json

| Key | Content |
|---|---|
| `receipt`, `glb`, `sha256` | the receipt and the reviewed export |
| `states` | `{name, t, q}` per state, with q the value of every joint |
| `tolerance`, `diagonal` | the base tolerance and the object's diagonal |
| `samples_per_link` | 2,000 |
| `links` | per link: `faces`, `watertight`, `tolerance`, `holes_closed` |
| `joints` | per moving joint: `type`, `parent`, `moving_links`, `samples`, `states` |
| `seconds` | the duration of the test |

After a failed test, the report holds `error`, `tolerance` null and empty `links` and `joints`. A test fails, for example, when the mesh nodes load as other meshes than the links. The render still shows the motion.

`args.json` holds `root`, `out`, `clay`, `views`, `candidate` (the host's copy), `links`, `orbit` (`[-45.0, 45.0]`, from `ORBIT_AZIMUTHS`) and `states`. Each state gives its `name`, `t` and `motions`, a 4 × 4 matrix per link.

### Output

The output lists the receipt, the candidate with its number of joints, the sheet and `report.json`. The states line reads, for example, `states s0, s1, s2: every joint at 0, 0.5, 1 of the way from lower to upper`. The next line explains the penetration numbers and gives the base tolerance, or reports `penetration check failed: <error>`. At most 11 joint rows follow (`MAX_REVIEW_ROWS`), each with one cell per state:

```
  lid (revolute > body): s0 none; s1 12.5%, deepest 0.031, most in body; s2 none
```

A last warning names the links that are not watertight, at most 8. For those links, inside and outside are uncertain. Such a link has a hole larger than 20% of its size, or edges in three or more faces.

## simulate

### Syntax

```
simulate
```

`simulate` runs the host check of a round's candidate on the current scene, while the agent is alive. The host check examines the joint tree and compares the surface with the original. The host check also sweeps each hinge and slide for clearance, measures each wheel and runs MuJoCo. The chapter "Host checks, the judge and LiDAR geometry" describes these steps.

### Steps

1. The session must be in the articulation mode.
2. The helper exports `candidate.blend` or takes the cached export. The export logs its own export events and counts as an export.
3. The host check gets the time that remains after the export: the larger of 30 s and 270 s minus the export's duration (`SIMULATE_MIN_S`, `SIMULATE_TIMEOUT_S`).
4. The run number N is the number of `simulate_started` events plus 1. The helper logs `simulate_started`.
5. The helper calls `validate.check` with the host's copy, the control folder, `S/original.glb` and the time.
6. In every case, the helper logs `simulate_done` and rewrites `run_budget.json`. `seconds` is the duration of the host check, capped at 270 s.
7. Without a report, the helper exits with `simulate NNN failed after X.X s`, with the error in parentheses when one exists.
8. The helper makes `simulate/` a real folder and creates `simulate/sNNN-<first 12 hexadecimal digits>/`. The helper writes the report there as `report.json`.

The host check reads the host's copy, because the agent can change its own copy meanwhile. The helper tests `simulate/` only at the end, because the agent can put a link there meanwhile. An existing folder gives `simulate/sNNN-... already exists; remove it and run simulate again`.

The whole helper stays under the Claude agent's command limit of 300 s. A helper left running therefore cannot hold the tool server. The host check keeps its report under the GLB's hash, unless a step fails. The host check at the round's end therefore reuses a `simulate` of the same bytes. `simulate` does not pin the reference ranges, so it never writes `control/ranges.json`. Without `HARPOR_MUJOCO`, the host check reports `sim_unavailable`.

### Output

```
simulate 001: exports/001.glb (new export), sha256 0123456789ab
outcome pass, scope none; details simulate/s001-0123456789ab/report.json
  r1 lid (revolute): pass, achieved [0, 1.5] of [0, 1.5]
```

The first line adds `, checked before` when the report comes from the cache. At most 8 requirement rows follow (`MAX_SIMULATE_ROWS`). Each row gives the requirement, its link or `not found`, the joint type and the outcome. The row adds the achieved range against the reference and the codes of its findings. A reduced span adds `reduced: P% of its span target of T rad`.

The surface row gives six shares: present, deleted, other texture coordinates (UVs), other material, flipped and added. A failed comparison gives `surface check failed: <error>` instead. At most 6 findings follow, ranked with structural ones first (`MAX_SIMULATE_FINDINGS`), each cut to 300 characters.

## The Blender scripts

The scripts in `harpor/agent/blender/` run inside Blender 5.2. They use only `bpy`, `bmesh`, `mathutils` and `numpy`, because the Blender of the agent's Singularity Image Format (SIF) image has no trimesh. Each script reads its arguments after `--` on its command line. The test environment has no Blender 5.2, so no test runs these scripts in real Blender. The fake Blender of the tests, `python -m harpor.agent.fake_agent --blender`, follows their file contracts instead.

| Script | Caller | Arguments after `--` | Timeout |
|---|---|---|---|
| `make_candidate.py` | `controller.build_candidate` | ORIGINAL.glb CANDIDATE.blend | 300 s |
| `export_glb.py` | `tools.export_glb`, with the `.blend` | OUT.glb REPORT.json | 180 s |
| `review.py` | `tools.review`, `controller.make_previews` | ARGS.json | 300 s |
| `review_articulation.py` | `tools.review_articulation` | ARGS.json | 300 s |
| `set_joint.py` | `tools.set_joint`, with the `.blend` | OUT.json CHILD SPEC | 120 s |
| `add_part.py` | `tools.add_part`, with the `.blend` | OUT.json NAME SOURCE SPEC | 180 s |
| `move_faces.py` | `tools.move_faces`, with the `.blend` | OUT.json SOURCE TARGET SPEC | 180 s |
| `split_parts.py` | `harpor.parts.stage.split` | POSED.glb FACES.npz OUT.glb REPORT.json | 600 s |
| `turntable.py` | `harpor/webapp/turntable.py` | ARGS.json | 1,200 s |

Five more files are modules that the scripts import: `render_common.py`, `crop.py`, `cutting.py`, `part_cut.py` and `part_select.py`. A script puts its own folder first on `sys.path` before it imports them. `crop.py` and `part_select.py` use plain numpy, so the tests import them without Blender.

### make_candidate.py

The controller builds `work/candidate.blend` from `work/original/original.glb` before the clock starts. The log goes to `control/candidate.log`. The script runs four steps:

1. The script loads the factory settings with an empty scene.
2. It imports the GLB with the stock glTF importer, which maps glTF axes onto W.
3. It packs every image into the file (`bpy.ops.file.pack_all`), so the `.blend` does not depend on file paths.
4. It saves the scene as the `.blend`.

### export_glb.py

Blender opens the `.blend` and runs the script with the staged GLB path and the staged report path:

1. `mesh_box` computes the world box of the visible meshes after their modifiers, as the export applies them. A scene without visible meshes makes the script fail.
2. The script lists the visible objects that hold the custom property `harpor_joint`.
3. The script exports with the stock glTF exporter. The options are `export_format="GLB"`, `export_yup=True`, `export_apply=True`, `use_visible=True`, `export_materials="EXPORT"`, `export_image_format="AUTO"`, `export_extras=True`, and no cameras or lights.
4. The script reads the GLB's JSON chunk: the names of the nodes that hold a mesh, and the joint in the `extras` of each node.
5. The script loads the factory settings again and imports the GLB. A GLB without meshes raises `the re-imported GLB has no meshes`.
6. The script computes the box of the imported meshes and collects the warnings.
7. The script counts the triangles of the imported meshes and writes the report.

`export_yup=True` applies the axis conversion from Blender's world to glTF axes exactly once, and no script adds a manual rotation. `use_visible=True` leaves hidden reference copies and helper objects out. `export_extras=True` writes custom properties into the node's `extras`. The joint that `set_joint` stores on an object therefore travels inside the GLB.

The warnings are:

- `re-imported bounding box differs from the .blend; a 90 degree X turn means a wrong axis conversion`, when a box corner moves more than 1% of the box diagonal.
- `a mesh has no material`, when a mesh has no material slot or an empty one.
- A joint warning, when the joints on the scene objects differ from the joints on the GLB nodes. The warning adds that the export can leave out an object under a hidden parent.

The report holds these keys:

| Key | Content |
|---|---|
| `meshes` | the imported mesh objects |
| `materials`, `images` | the materials and images after the second import |
| `triangles` | the triangles of the imported meshes |
| `bbox_blend`, `bbox_glb` | `[min, max]` before the export and after the second import |
| `nodes` | the names of the nodes that hold a mesh |
| `joints` | `{node name: joint}`, parsed from JSON text when possible |
| `warnings` | the warnings |

### render_common.py and crop.py

`render_common.py` holds the render code that `review.py` and `review_articulation.py` share. Its functions set up the scene (`setup`), place cameras (`place_camera`, `look_at`), define the extra views (`orbit_views`, `detail_views`) and crop input views (`input_camera`). Further functions import a GLB, collect vertices, measure boxes, read and write images, put renders on white, render one asset and pack the sheet. The section "The review sheet" describes each step. `turntable.py` uses four of its names: `CV_TO_BLENDER_CAMERA`, `import_glb`, `look_at` and `points`.

`crop.py` holds `project`, `crop_window` and `crop_camera` in plain numpy, with a margin of 0.08 and a minimum size of 32 px by default. The section "Input-view rows and their crops" describes them.

### review.py

`review.py` reads `args.json` and runs these steps:

1. The script calls `setup` with the clay option.
2. It imports the original and, when `args.json` names a candidate, the candidate. The candidate is the main asset of the overlay, or the original when there is no candidate.
3. It applies the tints to the candidate's objects.
4. It collects the vertices of each asset and computes the center and the diagonal D of their union box.
5. It builds the views: the input views from the manifest, the six orbit views and the detail views.
6. For each view, it crops an input view, places the camera, renders each asset to `<view>_<asset>.png` and builds the row.
7. It writes `sheet.png`, then `review.json`.

### review_articulation.py

`review_articulation.py` reads the `args.json` of `tools.review_articulation`:

1. The script calls `setup` with the clay option.
2. It renames the sun and the camera with the prefix `__harpor_`, so they cannot take a part's name.
3. It imports only the candidate.
4. It clears the animation data of every object and of its shape keys. Otherwise an exported action sets the poses at render time.
5. It clears every parent and keeps each object's world matrix.
6. It finds a mesh object for every link, or raises `the candidate has no mesh objects named [...]`.
7. It keeps each link's rest matrix. A state places each link at its motion times its rest matrix.
8. It poses every state, collects the vertices and computes the center and diagonal of all states together.
9. It builds the views: the input views and two orbit views at -45° and +45° from the front, 25° down.
10. For each view, it renders every state to `<view>_<state>.png`.
11. It writes `sheet.png` and `render.json`.

The script does no joint arithmetic, because the host computes the motions. The input crops cover the part in every state.

An input row holds the photo, then one panel per state. An orbit row holds one panel per state. Two orbit rows never fit in the width of a photo row, because 2K panels exceed K + 1 for K of 2 or more. Each orbit view therefore keeps its own row. `render.json` holds `clay`, `states` (the names), `views` (the crop, scale and one file per state), `center` and `diagonal`.

### set_joint.py

Blender opens `candidate.blend` and runs the script with OUT.json, the child and the joint as JSON text:

1. The script parses the joint and creates OUT.json exclusively, before it changes anything. An existing file stops the script with the scene as it was.
2. It finds the child among the objects of the file. A child that is not a mesh object gives `no mesh object is named 'X'`. A hidden child gives `X is hidden, so export_glb leaves it out; show it first`.
3. It keeps the child's previous joint. The script parses the stored value as JSON when possible.
4. It stores the new joint as the custom property `harpor_joint`, as JSON text, or deletes the property for null. A string goes in as it is, which is how the undo restores an old value.
5. It packs the images and saves the file under its own name. A pack error, such as an image without a file, becomes a warning, and the file still saves.
6. It lists what `export_glb.py` exports from this scene: the joints of the visible objects, the visible mesh objects (`links`) and the holder of each link.
7. It writes OUT.json.

OUT.json holds `ok`, `error`, `child`, `previous`, `warnings`, `joints`, `links`, `holders` and `seconds`. The `.blend` changes, so its hash changes, and the next export runs again.

### split_parts.py

The parts stage of an articulated job runs `split_parts.py` in the agent's SIF image (see the chapter "Articulated objects"). The inputs are `J/run/posed.glb` and the face vote `J/run/parts/faces.npz`. The outputs are `J/run/parts.glb` and `J/run/parts/split_report.json`, and the log goes to `J/run/parts/split.log`. `faces.npz` holds three arrays. `part` gives one part number per face of `posed.glb` as trimesh loads it. `names` gives the part names, base first, and `centroids` gives each face's centroid in W.

1. Import and join. The script imports `posed.glb` and bakes each object's world matrix into its mesh. It removes every object that is not a mesh and joins the meshes into one object. The name `__harpor_source` keeps that object from taking a part's name.
2. Face mapping. With D the diagonal of the centroids' box, the tolerance is 1e-4 D. When each polygon center matches the centroid of the same index, the part numbers apply directly (`mapping` `order`). Otherwise a k-dimensional tree (KD-tree) gives each polygon the part of its nearest centroid within the tolerance (`mapping` `nearest`). A polygon without a match goes to the base, and a warning counts such polygons.
3. Attributes. The script stores the part number in the face attribute `harpor_part`. It clears custom split normals, when the mesh has them, and shades the mesh smooth.
4. The weld. `remove_doubles` merges the vertices within 1e-6 D, which joins the vertices that the glTF import splits. Shared edges are then shared, so the edges between parts become known.
5. The cut. Every edge between faces of different parts gets 1 in the edge layer `harpor_seam` and becomes sharp. Such an edge is a **cut edge**.
6. One object per part. For each part, the script copies the mesh and deletes the faces of other parts. The cut edges are then boundary edges. `cutting.cap` closes the holes, and Blender's mesh validation runs. The script leaves out a part without faces and adds a warning.
7. Export and test. The script exports as `export_glb.py` does, imports the GLB again and compares the mesh object names with the parts that have faces.

`split_report.json` holds `faces_in`, `faces_npz`, `mapping`, `unmatched`, `welded_vertices`, `custom_normals_cleared`, `parts`, `names_again`, `warnings` and `seconds`. Each part record holds `name`, `faces`, `cap_faces`, `holes`, `open_seam_edges` and `fill`. The script writes the report before it fails on a name mismatch, so the report exists either way.

### cutting.py

`cutting.py` holds the cut-and-cap code that `split_parts.py` and `part_cut.py` share. A **cap face** is a face that closes a cut. `cap(bm, sl)` closes the holes that the cut edges bound and makes the new faces caps:

1. `fill` runs `edgeloop_fill` on the open cut edges.
2. `fill` runs `holes_fill`, with no limit on the number of sides, on the cut edges that are still open.
3. For each remaining closed chain of open cut edges (`loops_of`), `fill` adds a vertex at the chain's mean and a fan of triangles.
4. Each new face turns to match its first neighbor that is not a cap (`orient`). The face gets material 0 and flat shading.
5. All corners of each new face get one texture coordinate: the mean UV of the neighboring faces at its vertices (`mean_uv`).
6. Every cap with more than 3 corners becomes a fan of triangles from its center (`poke`).

The order of the fill operators has a reason. On a real MV-SAM3D chair, Blender 5.2's `holes_fill` and `edgenet_fill` leave some simple loops open, and `edgeloop_fill` closes them. The fan of step 6 replaces a triangulation that leaves zero-area slivers on a bent cut loop. `orient` reverses a face that runs along a shared edge in the same direction as its neighbor, because a consistent winding needs opposite directions. `loops_of` drops a chain that does not close or has fewer than 3 vertices.

`cap` returns the number of faces that the fill steps make, before step 6, and the names of the fill methods used. The reports call this number `holes`. One UV for every corner is the mark of a cap. `harpor.agent.surface` uses that mark to tell a cap from the object's own surface, and `move_faces.py` uses it to find old caps.

### part_cut.py

`part_cut.py` holds what `add_part.py` and `move_faces.py` share:

- `TAG` (`harpor_new`) is an integer face layer. Its values are `REST` 0, `NEW` 1, `CANDIDATE` 2 and `CAP` 3. `SEAM` (`harpor_seam`) is the edge layer of cut edges.
- `layers(bm)` gets or makes both layers and sets them to zero. The layers must exist before the code reads any element, because a new layer invalidates the elements.
- `arrays(bm, M)` returns the vertices and face centers in W, the vertex indices of each face and the face pairs of each shared edge.
- `diagonals(bm, M)` returns the box diagonal in the object's own frame and in W, or 1.0 for a mesh without extent.
- `select(bm, tl, spec, M, source)` tags the selected faces `NEW` (see below).
- `pieces` counts the connected pieces of the faces with one tag, by shared edges.
- `mark_cut` makes every edge between faces of different tags a sharp cut edge.
- `piece(me, new_name, keep, warnings)` copies the mesh, keeps the faces with one tag, caps the cut holes and removes both layers. The function returns the mesh and `faces`, `cap_faces`, `holes`, `fill` and `open_cut_edges`.
- `mesh_area`, `is_cap`, `shown_meshes`, `link` and `save` serve both scripts. `link(name)` returns a visible mesh object or raises an error, and `save` packs the images and saves the `.blend`.

For a faces file, `select` tags the listed polygons `NEW` first and welds the vertices afterwards. The weld comes second, because the weld can drop a face and renumber the polygons. The weld distance is 1e-6 of the box diagonal in the object's frame.

For planes, `select` welds first and then runs these steps:

1. The function turns the normals into unit vectors (`unit_planes`). The tolerance is 1e-6 of the box diagonal in W.
2. It finds the faces with at least one vertex on the normal's side of every plane (`inside`, `touching`).
3. It splits those faces into pieces connected by shared edges (`components`) and takes the piece with the face center nearest the seed (`nearest_piece`). Without such a piece, it raises `no face of SOURCE has a vertex on the normal's side of every plane`.
4. It tags that piece `CANDIDATE` and cuts the piece along each plane with `bisect_plane`. Each plane first moves into the object's frame. The point goes through the inverse world matrix, and the normal through the transpose of the matrix's upper-left 3 × 3 block.
5. Among the `CANDIDATE` faces whose center lies in the region, it takes again the piece nearest the seed and tags that piece `NEW`. Without one, it raises `the planes select no face`.

Only the faces near the chosen piece take the cut, so the cut edge is straight and the rest of the source keeps its faces. The selection misses a face that crosses the region without a vertex in it.

### part_select.py

`part_select.py` holds the selection arithmetic in plain numpy. A plane is `[px, py, pz, nx, ny, nz]`. The region is the set of points on the normal's side of every plane. One plane gives a half space, two planes a wedge and six planes a box. Nothing in the code knows what the part is, so the same code selects a panel, a block or a disc.

| Function | Rule |
|---|---|
| `face_indices(values, n)` | sorted distinct indices of a 1-D integer array in [0, n), or of a boolean mask of n values |
| `unit_planes(planes)` | a (k, 6) array with unit normals |
| `inside(points, planes, tol)` | dot(x - p, n) ≥ -tol for every plane |
| `touching(vertex_in, faces)` | a face with any vertex in the region |
| `components(n, pairs, mask)` | a piece number per masked face, -1 elsewhere, and the number of pieces |
| `nearest_piece(labels, centers, seed)` | the piece of the face center nearest the seed, or -1 |

`components` is a union-find over the pairs of faces that share an edge. The pieces get numbers in the order of their first face. `face_indices` refuses an empty array, an array that is not 1-D and a non-integer array. The function also refuses a mask of the wrong length, a mask that selects nothing and an index out of range. `unit_planes` refuses an empty list, a value that is not finite and a normal shorter than 1e-12.

### add_part.py

Blender opens `candidate.blend` and runs the script with OUT.json, the name, the source and the selection. The script creates OUT.json exclusively before it changes anything. Then the script runs `cut`:

1. `cut` takes the source as a visible mesh object (`link`). An existing object of the new name raises `an object named 'NAME' exists already`.
2. It sums the area of all visible meshes. When other objects share the source's mesh, `cut` copies the mesh first, so only the source takes the cut.
3. It loads the mesh into a `bmesh` and makes the layers. A source without faces raises an error.
4. It runs `select`. An empty selection raises `the selection holds no face`. A selection of every face raises `the selection holds every face of SOURCE; a part is a piece of it`.
5. It counts the pieces of the part and the areas of the part and the source. It marks the cut edges and writes the mesh back.
6. It makes two meshes with `piece`: the new part, and the rest of the source. The source object takes the second mesh under its old mesh name.
7. It creates the new object with the part's mesh. The object joins the source's collections and copies its parent, parent type, parent bone, parent inverse matrix and own transform.
8. It refuses a new object that Blender names otherwise. It computes the part's box in W, saves the `.blend` and sets `ok`.

The new mesh comes from a copy of the source's mesh, so the new part keeps the source's materials and UVs. The new object has no joint. Any error leaves the `.blend` on disk unchanged, because the script saves only at the end of `cut`. An error of another type than `ValueError` gets its type name in front.

OUT.json holds `ok`, `error`, `name`, `source` and `warnings`. The record also holds `part` and `rest` (the counts of both sides), `pieces`, `area`, `share_of_source`, `share_of_object`, `box` (`min` and `max` in W), `links` and `seconds`. The areas use the mesh's own coordinates. These areas equal areas in W for the parts of a split, whose objects have identity transforms.

### move_faces.py

Blender opens `candidate.blend` and runs the script with OUT.json, the holder (SOURCE), the owner (TARGET) and the selection. The script splits the two objects again as one surface with a new labeling, as `split_parts.py` splits the whole object. Neither object then keeps faces inside it. A link that is not closed gives the finding `clearance_missing` in the host check.

1. The script refuses the same object twice and takes both as visible mesh objects. Their world matrices must agree within 1e-9, because a part object is never moved, rotated or scaled.
2. It copies SOURCE's mesh and tags the selected faces `NEW` and the others `REST` (`tagged`). The caps of earlier cuts get `CAP`, whatever the selection says.
3. It refuses a selection without own faces (`the selection holds no face of the part's own surface`). It refuses a selection of all of SOURCE's own surface, because such a move removes the link.
4. It copies TARGET's mesh and tags its own faces `NEW` and its caps `CAP`.
5. It joins the two copies with `bpy.ops.object.join`, which merges material slots, UV layers and face tags. It joins copies, because the join deletes every object but the active one.
6. It welds the joined mesh. The seam between the two copies closes, because both copies come from one surface.
7. It deletes the caps. The edges that bound them become cut edges where they are open, which are the holes toward other parts.
8. It marks the edges between `REST` and `NEW` faces as cut edges and counts the pieces of each side.
9. It makes two meshes with `piece`. SOURCE takes the `REST` faces and TARGET the `NEW` faces, each capped again. An object without faces left raises an error.
10. It removes the temporary objects, saves the `.blend` and sets `ok`.

The script sets no edge mark before the join, because edge marks do not survive the join in Blender 5.2, while face tags do. Both objects keep their names, joints, transforms, parents and collections. OUT.json holds `ok`, `error`, `source`, `target`, `warnings`, `moved`, `area`, `share_of_source`, `after`, `links` and `seconds`. `moved` counts the faces that change sides, without caps. `after` gives per object `faces`, `cap_faces`, `holes`, `fill`, `open_cut_edges` and `pieces`.

### turntable.py

The web app's 360-degree video renders one GLB as PNG frames with `turntable.py`. The web app's step `harpor/webapp/turntable.py` calls the script and encodes the frames. That step belongs to the chapter "The web app server, the job runner and the command line". `args.json` holds these keys:

| Key | Default | Meaning |
|---|---|---|
| `assets` | none | exactly one `{path, matrix}` |
| `frames_dir` | none | the folder of the frames |
| `frames` | 180 | the number of frames |
| `fps` | 30 | the frame rate of the scene |
| `panel` | 640 | the side of the square image, in pixels |
| `samples` | 32 | the Cycles samples |
| `elevation` | 0 | the camera's angle above the horizontal, in degrees |

The web app passes 240 frames, 30 fps, 720 px, 32 samples and an elevation of 20°. The script runs these steps:

1. The script refuses arguments without exactly one asset and a `frames_dir`.
2. It sets up Cycles as `render_common.setup` does, with linear keyframe interpolation and a world of gray 0.82. The sun matches the review's sun. The film is not transparent.
3. It imports the GLB. With a `matrix` (4 × 4, row by row), it puts the matrix in front of each root object's world matrix. The matrix maps the GLB's Blender world into W, for example to turn an aligned GLB upright.
4. It parents every root object to an empty `pivot` at the center of the box, and each object keeps its place.
5. It keys the pivot's rotation about Blender's y axis: 0 at frame 1 and -2 pi at frame `frames + 1`. W's up axis is -y, so the asset turns once about the up axis. The render skips the last key frame, so the frames loop.
6. It places the camera at 1.3 r / tan 15° from the center, with r half the box diagonal and a FOV of 30°. The camera looks along +z of W from `elevation` above. The clip range runs from 0.001 to 1000 times that distance.
7. It renders the animation into `frames_dir` as 8-bit red, green and blue (RGB) PNG files `0001.png`, `0002.png` and so on, with persistent data between frames.

At the center plane, the image is 2.6 r wide. The sphere of radius r then appears with an angular radius of about 12°, inside the 15° half-angle, from any direction.

## The LiDAR sculpt helper

The agent's command folder also holds `lidar_sculpt`, with `lidar_sculpt.py` and `sculpt_math.py`. Unlike the nine helpers, `lidar_sculpt` runs Blender in the agent's own container and does not use the tool server:

```
blender -b --factory-startup --disable-autoexec /work/candidate.blend \
    --python-exit-code 1 --python lidar_sculpt.py -- --receipt R --patch L1 --op plane
```

`lidar_sculpt` makes one bounded plane or push pass on one region of a review's `lidar.json`, in a session in `sculpt` mode. The helper keeps the reviewed scene in `sculpt/` for a rollback. Its rules belong to the chapter "Host checks, the judge and LiDAR geometry".

## Tests

The tests run without Blender. `harpor.agent.fake_agent` stands in for the agent and, with `--blender`, for Blender.

| Test file | What it verifies |
|---|---|
| `tests/test_crop.py` | the crop window with its margin, clipping and fallback, the 32 px minimum, the pixel map of `crop_camera`, and `project` behind the camera |
| `tests/test_part_select.py` | the plane selection on a panel, a disc and a block in a shell, an empty region, the helper functions, bad face files and bad planes |
| `tests/test_validate.py` | the lids of `close_holes`, the poses of `sweep_poses` and the closed copies of `link_meshes` |
| `tests/test_webapp_turntable.py` | `turntable.py` on stand-ins for `bpy` and `mathutils` |

`tests/test_agent_controller.py` drives scripted sessions through the controller and the tool server. Its helper tests cover these topics:

- The transport: bad requests, the argument limits, no import from the work folder and one client script per helper. A stop ends a running helper and its MuJoCo.
- The clock: forged events and an edited `run_budget.json` change nothing. Exports extend the deadline within their caps, a running export pauses the clock, and failed exports cannot stack.
- More clock tests: the 600 s cap, the exact timeout, a launch failure and the atomic budget file. Others cover `simulate` time, round budgets, the time-left line and planning rounds.
- The export: the cache, no write through links and the hash of Blender's own bytes. Others cover a swapped folder and host copies that no Blender run can change.
- The review: the detail rig, the tints, a receipt folder swapped during the render, and the previews.
- `checkpoint` and `finish`: an intact receipt, the limitation cap, the verdicts per mode, the size refusal, `printable` and the articulated tests.
- The articulation helpers: argument tests, the undo of a refused joint, and cuts and moves with their events and backups. Others cover penetration with welded links, chains, groups and thin parts.
- The output: the 20-line limit of every helper and `simulate` inside a session.
