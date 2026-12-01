# Constants

This appendix lists the named constants of the code, grouped by file, with their values. The chapter in the last column explains how each one is used.

## agent_step.py

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `AGENTS` | astra codex, opus claude, fable claude | web app agent to controller agent | 7 |
| `ARTICULATED_BUDGET_S` | 1500.0 s | an articulation's build round; chosen 2026-11-25 after chair runs of 1,031 and 1,152 s | 7 |
| `BUDGET_S` | 900.0 s | a refinement's build round (equal to the controller's) | 7 |
| `EFFORT` | opus xhigh, fable high | default Claude effort per model | 7 |
| `REDACTED` | `[redacted API key]` | replacement of a key in `J/agent` files | 7 |

## app.js

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `ACTIVE` | analyzing, queued, running | Statuses of a running job, one phase for the tabs | 13 |
| `AGENTS` | astra: OpenAI key, `sk-...`; opus and fable: Anthropic key, `sk-ant-...`; none: no key | Key label and placeholder of each agent | 13 |
| `BUILD` | 19 stages from `extract` to `package` | Build stages that the progress bar counts | 13 |
| `DIFF_SPAN_MM` | 15 mm | Gap of full color in Compare with DA3 | 13 |
| `EDGE` | 24 px | Margin of the scrolled tab bar and its faded edge | 13 |
| `EFFORT_DEFAULT` | opus xhigh, fable high | Default effort shown in the Effort menu | 13 |
| `EFFORTS` | low, medium, high, xhigh, max | Effort levels | 13 |
| `FIELD_HALF` | tan 25° | Half of the 50° vertical field of the LiDAR viewer | 13 |
| `FRAME_HALF` | 0.35 | Half height of the camera frame over its depth | 13 |
| `HELP_AT` | list add-job, lidarfail lidar, topics, review, partsreview parts, tabs to their sections, log status | Help link target of each screen | 13 |
| `Jobs list poll` | 5000 ms | Interval of `pollList` | 13 |
| `JOINTS` | revolute, prismatic, fixed, unknown | Joints of a typed part list | 13 |
| `LiDAR viewer controls` | drag 0.01 rad per px, keys 5°, zoom factor 1.2, wheel exp(0.001 × deltaY) with 16 times for line mode | Viewer input steps | 13 |
| `LiDAR viewer distances` | orbit 0.02 to 200 m, start at least 0.05 m, near 0.02 × distance, far 200 × distance | Viewer camera limits | 13 |
| `LiDAR viewer sizes` | scan 2 px, used and diff 4 px, camera lines 1 px, pyramid depth 0.1 × start distance, default aspect 4:3 | Viewer drawing sizes | 13 |
| `Log follow margin` | 30 px | The log follows its end within this distance | 13 |
| `Log length` | 200,000 characters | The log keeps its last characters | 13 |
| `MV_WAIT_MS` | 10000 ms | Wait for the model-viewer element before a viewer offers its file | 13 |
| `NEEDS_YOU` | review, ready, choose_topic, failed | Jobs list rows that wait for the user | 13 |
| `OPTIONAL` | `turntable` | A failed optional stage still leaves the job done | 13 |
| `PITCH_MAX` | 89° | Pitch limit of the LiDAR viewer | 13 |
| `Sharpness chart` | 600 × 60, line at 0.6, values clipped at 1.5 | Inputs tab chart | 13 |
| `Stage clock tick` | 1000 ms | Interval of `tick` | 13 |
| `TAB_OF` | ready Settings; analyzing, queued, running Log; review, choose_topic Inputs; done Results; failed, cancelled Log | First tab of each status | 13 |
| `Upload rate floor` | 1 byte per second | Lowest rate in the time left | 13 |

## app.js (metricScale)

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `Metric scale match` | relative 1e-4 | The record's views and spread show only when its scale matches the placement's | 13 |

## app.js (ring)

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `Top view radius` | 1.3 × farthest camera, mark unit radius / 30 | Review plot scale | 13 |

## app.js (seekInput)

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `Seek offset` | 0.001 s | Added to a view's time in the preview | 13 |

## app.js (snap)

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `Snap window` | 0.25 s | A manual pick shows on the sharpest frame within this time | 13 |

## app.js, demos.py

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `MODEL_NAME` | `gpt-6.2-astra`, `claude-opus-5-5`, `claude-fable-5-2` and their names | Model names in the Results rows and the demo facts | 13 |

## app.js, demos.py (KIND)

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `KIND_LABEL` | video, rosbag, Stray capture | Input kind labels | 13 |

## app.js, index.html

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `Picks` | 2 to 12 | Manual picks, and the range of the Number of views slider (default 6) | 13 |

## blender/turntable.py

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `camera distance` | `1.3 r / tan(15°)` | r is half the box diagonal | 12 |
| `field of view` | 30° | horizontal and vertical | 12 |
| `script defaults` | 180 frames, 30 fps, 640 px, 32 samples, elevation 0 | used without arguments | 12 |
| `world and light` | gray 0.82, sun energy 3.0 | render setup | 12 |

## claude_agent.py

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `API_IMAGE_BYTES` | 3,750,000 | largest image; its base64 stays under 5 MB | 7 |
| `BETAS` | `server-side-fallback-2026-07-01` | beta of the refusal fallback | 7 |
| `COMMAND_TIMEOUT_S` | 300.0 s | time per bash command | 7 |
| `DROP_ENV, DROP_PREFIXES` | `BASH_ENV`, `ENV`; `ANTHROPIC_`, `OPENAI_`, `CODEX_` | variables never passed to the host shell | 7 |
| `editor listing depth` | 2 levels | folder view of the text editor | 7 |
| `EXIT` | ended 0, refusal 2, api_error 3, interrupted 130 | exit codes; 1 for any other error | 7 |
| `IMAGE_BUDGET_BYTES` | 24,000,000 | base64 bytes of all images of a session (request limit 32 MB) | 7 |
| `JPEG_QUALITIES` | 92, 80, 70 | JPEG qualities tried in order | 7 |
| `JSON_RETRIES` | 2 | re-issues of a turn whose tool input did not parse | 7 |
| `KEEP_HEAD, KEEP_TAIL, TRIM_AT` | 8 KiB, 256 KiB, 1 MiB | in-memory trim of running command output | 7 |
| `LOG_OUTPUT_CHARS` | 4000 | tool output kept in a `tool_result` log line | 7 |
| `MAX_IMAGE_B64` | 2,500,000 | base64 bytes of an image sent as it is or as PNG | 7 |
| `MAX_IMAGE_SIDE` | 2576 px | long side of an image sent to the model | 7 |
| `MAX_IMAGES` | 100 | images per session | 7 |
| `MAX_OUTPUT_CHARS, HEAD_CHARS` | 30000, 2000 | bash output cap and kept head | 7 |
| `MAX_PAUSE_TURNS` | 5 | `pause_turn` continuations in a row | 7 |
| `MAX_READ_BYTES` | 64 MiB | largest file that the editor or `view_image` reads | 7 |
| `MAX_RETRIES` | 4 | SDK retries of connection errors, 408, 409, 429, 5xx | 7 |
| `MAX_TOKENS` | 64000 | output tokens per request | 7 |
| `MAX_VIEW_CHARS` | 30000 | text editor output cap | 7 |
| `POLL_S, DRAIN_S` | 0.5 s, 0.5 s | shell liveness poll, drain after an exit | 7 |
| `RETRY_BACKOFF_S` | 2.0 s, doubled each time | wait before a stream re-issue | 7 |
| `RETRY_TYPES` | `rate_limit_error`, `api_error`, `overloaded_error` | retryable error events | 7 |
| `STREAM_RETRIES` | 3 | re-issues of a stream that broke off | 7 |

## containers/Dockerfile

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `docker CLI` | 27.5.1 (static) | starts the sibling containers | 2 and 3 |
| `MAX_JOBS default` | 16 | parallel compile jobs of the image build | 2 and 3 |
| `TORCH_CUDA_ARCH_LIST default` | `8.0;8.6;8.9;9.0` | Ampere, Ada, Hopper | 2 and 3 |

## containers/Dockerfile, containers/harpor-docker

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `HARPOR_IMAGE default` | `harpor:0.1` | image tag | 2 and 3 |

## containers/entrypoint.sh

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `container port` | 8765 | `serve` listens on 0.0.0.0:8765 | 2 and 3 |

## containers/harpor-agent.def, containers/Dockerfile

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `agent tool versions` | Node.js 24.21.0, Codex CLI 0.171.0, Blender 5.2.2 | same in both images | 2 and 3 |

## containers/harpor-docker

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `--shm-size` | 16g | shared memory of the container | 2 and 3 |

## controller.py

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `BUDGET_S` | 900.0 s | a build round's budget; the paper's 600 s ran out in every GPT-6.2-Astra build of 2026-11-21 | 7 |
| `CLAUDE_EFFORT` | `xhigh` | default effort of the claude agent | 7 |
| `CLAUDE_EXIT` | 0 ended, 2 refusal, 3 api_error, 130 interrupted | names of Claude exit codes | 7 |
| `CODEX_ENV` | `CODEX_HOME=/session/codex_home` | Codex container variable | 7 |
| `CODEX_EXIT` | 0 success, 1 error_or_interrupted, 130 cancelled, 143 terminated | names of Codex exit codes | 7 |
| `CODEX_KEY_WRAPPER` | `sh -c 'export CODEX_API_KEY="$OPENAI_API_KEY"; unset OPENAI_API_KEY; exec "$@"' codex` | moves the key into the variable that Codex reads | 7 |
| `CONTAINER` | `apptainer exec --nv --containall --no-mount bind-paths` | start of every Apptainer command | 7 |
| `DNS_FILES` | `/etc/resolv.conf`, `/etc/hosts` | bound read-only in the Codex container only | 7 |
| `DOCKER` | `docker:` | prefix of a docker sandbox name | 7 |
| `DOCKER_RUN` | `docker run --rm --init --entrypoint= --gpus all --label harpor.sandbox=1` | start of every docker sandbox command | 7 |
| `find_key chunk` | 50 MiB | read size of the key search | 7 |
| `FINDING_KEYS` | `code`, `requirement`, `link`, `measured`, `expected` | the keys of a finding in `result.json` rounds | 7 |
| `HELPER_ENV` | `HARPOR_TOOL_SOCKET`, `PREPEND_PATH` | variables of both agent containers | 7 |
| `KEY_NAMES` | `OPENAI_API_KEY`, `ANTHROPIC_API_KEY` | key lines that `read_keys` reads | 7 |
| `LIDAR_WORSE` | the host's LiDAR check found it worse than the original on reserved returns | reason of an ineligible candidate | 7 |
| `LOGS` | codex `codex.jsonl`, claude `claude.jsonl` | each agent's log in `S/session` | 7 |
| `MAX_BUILDS` | 3 | builds and repairs per session (paper A.4) | 7 |
| `MODES` | `refinement`, `articulation` | session modes | 7 |
| `NETWORK` | regular expression of package installs, downloads, git fetches and Python HTTP calls | flags shell commands that look like network use | 7 |
| `network_commands limit` | 5 commands, 200 characters each | size of `result.json` `network_commands` | 7 |
| `OUTCOMES` | `pass`, `fail`, `inconclusive`, `unassessed` | requirement outcomes | 7 |
| `RANK` | round outcome pass, required requirements passing, LiDAR regions resolved, LiDAR gain, source not an export, version | rank terms of a stored candidate, in order | 7 |
| `REPAIR_BUDGET_S` | 450.0 s | a repair round's budget | 7 |
| `ROUND_BUDGET_S` | repair 450.0 s, replan 300.0 s | budgets of later rounds | 7 |
| `ROUND_FILES` | `codex.jsonl`, `claude.jsonl`, `stderr.log`, `claude_stdout.log`, `last_message.txt`, `prompt.txt` | files that `start_round` moves to `session/rounds/NN/` | 7 |
| `run_agent defaults` | `poll_s` 0.5 s, `kill_after_s` 5.0 s, `finish_wait_s` 3.0 s | watchdog poll, grace before SIGKILL, wait after `finish` | 7 |
| `SIZE_RATIO` | (0.5, 2.0) | a GLB whose every box side shrank below 0.5 or grew past 2.0 times is not delivered | 7 |

## controller.py (check_size)

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `size thin side` | 1% of the longest original side | sides below this are left out of the size test | 7 |

## controller.py (find_key)

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `minimum key length` | 16 characters | shorter keys are not searched | 7 |

## controller.py (make_previews, build_candidate)

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `Blender timeouts` | 300 s | each job before the clock | 7 |

## controller.py (run_agent)

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `finish_wait_s` | 3.0 s | SIGINT this long after the finish event | 8 |

## crop.py

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `projection depth floor` | 1e-9 | points nearer than this are behind the camera | 8 |

## demos.py

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `CARD_FACTS, SHORT` | Size and Mass; 24 characters | Facts of a card, else other facts of at most 24 characters | 13 |
| `CLEAN_TEXT` | .json .log .urdf .xml .usda .txt .csv .md .yaml .yml .mtl .obj | Zip members that the guard reads and `clean_zip` cleans as text | 13 |
| `FILE` | `[A-Za-z0-9][A-Za-z0-9_.-]{0,63}` | Demo file name | 13 |
| `KEY_BYTES` | `sk-` and 20 or more such characters, with no such character before | Key shape in binary data | 13 |
| `KEY_SHAPE` | `sk-` and 16 or more of letters, digits, `_`, `-` | Key shape in text | 13 |
| `KEYS` | version, title, order, video, poster, model, facts, downloads | Allowed keys of `demo.json` | 13 |
| `MACHINE_PATH` | absolute paths under `/storage/<name>/`, `/home/`, `/Users/`, `/scratch/`, `/private/`, `/tmp/`, `/var/` | Paths of a machine that a demo must not hold | 13 |
| `MAGIC` | mp4 `ftyp` at 4, glb `glTF` at 0, zip `PK\x03\x04` at 0, jpg `\xff\xd8\xff` at 0 | First bytes of each type | 13 |
| `MARKER` | `<!-- demos -->` | Place of the gallery in `static/demos.html` | 13 |
| `MAX_FILE` | 25 MiB (26,214,400 bytes) | Largest demo file, the limit per file of Cloudflare Pages | 13 |
| `MAX_JSON` | 64 KiB | Largest `demo.json` and `placeholders.json` | 13 |
| `MAX_PLACEHOLDERS` | 12 | Most placeholder titles | 13 |
| `MAX_TITLE, MAX_FACTS, MAX_LABEL, MAX_VALUE` | 60, 8, 40, 160 | Title length, fact count, label length, value length | 13 |
| `NAME` | `[a-z0-9][a-z0-9-]{0,39}` | Demo folder name | 13 |
| `NO_DECODER` | `KHR_draco_mesh_compression`, `KHR_texture_basisu` | GLB extensions that a demo must not use | 13 |
| `PRIVATE` | private scene names, `table.mov`, `gator_private`, `private_bags`, `@login-ice`, case ignored | Private data that a demo must not hold | 13 |
| `TYPES` | `.mp4`, `.glb`, `.zip`, `.jpg` with their media types | Allowed demo file types | 13 |

## demos.py (holds_key)

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `SCAN_CHUNK` | 1 MiB, with a 32-byte overlap | Chunk of the key scan | 13 |

## demos.py (poster)

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `Poster quality` | JPEG quality 85 | Quality of `poster.jpg` | 13 |

## demos.py (slug)

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `Slug length` | 40 characters | Default demo name from the prompt | 13 |

## docker_guard.py

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `docker guard name` | `harpor-` and 12 hexadecimal characters | container name | 7 |
| `docker guard remove timeout` | 120 s | timeout of `docker rm -f NAME` | 7 |

## Dockerfile, harpor-agent.def

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `base images` | `ubuntu:22.04` (docker), `ubuntu:24.04` (SIF) |  | 2 and 3 |

## evidence.py

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `evidence version` | 4 | version of `control/evidence.json` | 7 |

## export_glb.py

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `box warning` | 1% of the box diagonal | re-import box shift that gives a warning | 8 |

## export_glb.py, set_joint.py

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `KEY` | `harpor_joint` | custom property and glTF extras key of a joint | 8 |

## frames.crop_intrinsics

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `crop box convention` | edge units, pixel i covers [i, i + 1) | box (0, 0, W, H) is the whole image | 2 and 3 |

## harpor-docker serve, open_slurm.sh

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `local port` | 8765 | default; harpor-docker publishes on 127.0.0.1 only | 2 and 3 |

## harpor/agent/bin/harpor_tool.py

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `SOCKET` | `/opt/harpor-agent/sock/tools.sock` | default socket path | 8 |

## harpor/agent/bin/lidar_sculpt.py

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `--strength default` | 1.0 | share of the measured correction | 9 |

## harpor/agent/bin/sculpt_math.py

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `cap` | least of 0.05 m, 1.5 times p95 discrepancy, 0.25 patch size | largest vertex move per pass | 9 |
| `correspondences minimum` | 10 | fewest correspondences of a pass | 9 |
| `CREASE_DEG, FACING_DEG` | 35, 40 degrees | patch growth and facing limits | 9 |
| `MIN_MOVABLE` | 4 | fewest movable vertices of a patch | 9 |
| `transition` | 0.06 of the patch size | plane falloff, and the push uses 2.5 times it | 9 |

## harpor/agent/blender/crop.py

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `crop margin, min size` | 0.08 of the long side, 32 px | crop window defaults | 8 |

## harpor/agent/blender/render_common.py

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `Blender sensor` | 36 mm, horizontal fit, lens = fx * 36 / width | OpenCV camera to Blender; world = inv(w2c) @ diag(1, -1, -1, 1) | 2 and 3 |
| `CV_TO_BLENDER_CAMERA` | diag(1, -1, -1, 1) | OpenCV camera axes to Blender camera axes | 8 |

## harpor/agent/blender/split_parts.py

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `split mapping tolerance` | 1e-4 × centroid diagonal | order match or nearest-centroid match | 10 |
| `split weld distance` | 1e-6 × centroid diagonal | remove_doubles before the cut | 10 |

## harpor/agent/claude_agent.py

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `COMMAND_TIMEOUT_S` | 300 s | Claude shell command limit that `SIMULATE_TIMEOUT_S` stays under | 8 |

## harpor/agent/controller.py

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `DOCKER_RUN` | `docker run --rm --init --entrypoint= --gpus all --label harpor.sandbox=1` | base of every sibling container | 2 and 3 |
| `LIDAR_WORSE` | "the host's LiDAR check found it worse than the original on reserved returns" | ineligibility reason | 9 |
| `previews and candidate timeouts` | 300 s each | `make_previews`, `build_candidate` | 8 |
| `size side cutoff` | 1% of the longest side | thinner sides are left out of the size rule | 11 |
| `SIZE_RATIO` | (0.5, 2.0) | the size rule of an agent delivery | 11 |

## harpor/agent/docker_guard.py

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `guard name` | `harpor-` + 12 hex digits; `docker rm -f` timeout 120 s | sibling container cleanup | 2 and 3 |

## harpor/agent/lidar_geometry.py

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `BLOCKING` | BOUNDARY, MIXED, CONF_LOW, EXCLUDED, HIDDEN (182) | flags that stop a return from being scored | 9 |
| `DEFAULT_MODE` | `inspect` | mode of a job record without `lidar_geometry` | 9 |
| `flags` | IN_MASK 1, BOUNDARY 2, MIXED 4, CONF_MISSING 8, CONF_LOW 16, EXCLUDED 32, OFFSET 64, HIDDEN 128 | per-return flags | 9 |
| `LEGEND` | (180, 30, 30), (255, 255, 255), (30, 60, 200) | too close, agrees, too far | 9 |
| `NOMINAL` | rosbag 0.03, 0.05, 0.08 m, stray 0.02, 0.03, 0.06 m | uncalibrated tolerances, other kinds 0.03, 0.05, 0.08 m | 9 |
| `PROFILES["livox"]` | range 0.010, endpoint 0.025, legend 0.05 m | calibrated Livox profile (2026-11-22, 1.4826 MAD 10.5 mm) | 9 |
| `PROFILES["synthetic"]` | range 0.002, endpoint 0.004, legend 0.02 m | calibrated test profile | 9 |
| `SURFACES` | 2 | version of the surface split in `baseline.json` | 9 |
| `VERSION` | 1 | evidence, scorer and settings version | 9 |

## harpor/agent/lidar_geometry.py (_icp)

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `ICP passes` | 8 | diagnostic rigid fit passes, Huber weights | 9 |

## harpor/agent/lidar_geometry.py (BASE)

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `coverage_tol, silhouette_tol` | 0.02, 0.01 | coverage and IoU loss allowed | 9 |
| `grazing_deg, crease_deg` | 75, 35 degrees | grazing ray limit, surface crease | 9 |
| `max_displacement_m` | 0.05 m | sculpt cap and see-through distance | 9 |
| `min_views, min_verify_views, min_samples` | 2, 1, 25 | region support | 9 |
| `miss_error_rel` | 0.25 | a miss as a share of the original's diagonal | 9 |
| `pose_tol_deg, pose_tol_rel` | 2 degrees, 0.02 | one viewpoint | 9 |
| `region_min_share` | 0.005 | smallest surface or region | 9 |
| `sample_cap, sample_grid_px` | 3,000, 6 px | balanced sample per view | 9 |
| `silhouette_px, correspondences` | 256 px, 1,500 | silhouette size, correspondences per region | 9 |

## harpor/agent/lidar_geometry.py (regions)

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `blob share, rings` | 0.7, 3 | a blob above 0.7 of its surface makes the whole surface a region, and patch and band add 3 rings | 9 |

## harpor/agent/physics_review.py

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `image sizes` | photo at most 400 px high, JPEG long side at most 2,400 px | judge image | 9 |
| `judge attempts` | 2 | requests per judgment | 9 |
| `text caps` | reason 2,000, why and repair 1,000 characters | parse limits | 9 |
| `TIMEOUT_S, PER_JOINT_S` | 600 s, 60 s | judge's MuJoCo run, plus per moving joint past the fourth | 9 |

## harpor/agent/server.py

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `COMMANDS` | the nine helper names | commands that the tool server accepts | 8 |

## harpor/agent/surface.py

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `CAP_UV_AREA` | 1e-12 | UV area under which a face is a cap | 9 |
| `FACTOR_TOL` | `6/255` | material factor difference | 9 |
| `IDENTITY` | 0.5 | smallest present share | 9 |
| `LIMITS` | deleted 0.02, uv 0.01, material 0.01, flipped 0.01 | surface finding limits, shares of native area | 9 |
| `MAX_IMAGE_PIXELS` | 8192 × 8192 | largest image decoded, and a larger one fails `compare` and `check_glb` | 9 |
| `NEAR` | 0.005 D | near-surface distance of an unmatched face | 9 |
| `NEIGHBOURS` | 16 | samples near a centroid for the facing test | 9 |
| `REGIONS` | 5 | lost-region boxes | 9 |
| `SAMPLES, MAX_SAMPLES` | 4 per (NEAR D)^2, 2,000,000 | candidate surface samples (at least 1,000) | 9 |
| `TILES, IMAGE_TOL` | 16, 6.0 of 255 | image tile grid and largest tile difference of the same image | 9 |
| `UV_TOL` | 1e-4 | UV corner move that counts as a change | 9 |
| `VERTEX_TOL` | 1e-5 D | vertex match distance | 9 |

## harpor/agent/tools.py

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `CODEX_MODEL, CLAUDE_MODEL, FABLE_MODEL` | `gpt-6.2-astra`, `claude-opus-5-5`, `claude-fable-5-2` | the model IDs | 11 |
| `EXPORT_TIMEOUT_S` | 180.0 s | cap of one export run and of its off-clock seconds | 8 |
| `MAX_HOLE` | 0.2 | lid on holes up to this share of a link's diagonal (owner, 2026-11-26) | 9 |
| `MAX_READ_BYTES` | 2 GiB | largest file `read_file` reads | 9 |
| `MAX_SIMULATE_ROWS, MAX_SIMULATE_FINDINGS` | 8, 6 | rows that `simulate` prints | 9 |
| `SAMPLES, DEPTH_TOLERANCE, THIN_TOLERANCE` | 2,000, 0.005, 0.25 | penetration samples and tolerances | 9 |
| `SIMULATE_TIMEOUT_S, SIMULATE_MIN_S` | 270 s, 30 s | `simulate` as a whole, and least time of its check | 9 |

## harpor/agent/validate.py

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `FINISHED` | complete or unchanged (refinement), articulated (articulation) | verdicts that end a round | 9 |
| `HOST_CHECK_TIMEOUT_S` | 600 s | time of the check at a round's end | 9 |
| `KEPT` | 0.5 | share of its own native area that a requirement's link keeps | 9 |
| `MAX_FEEDBACK, MAX_TEXT` | 6,000 and 300 characters | feedback length, and one string in it | 9 |
| `MAX_REST_SHARE` | 0.05 | share of moving samples that can lie deep in a neighbour (owner, 2026-11-26) | 9 |
| `MIN_HINGE` | 10 degrees (0.1745 rad) | smallest retained span of a hinge | 9 |
| `MIN_SHARE` | 0.2 | retained span's share of the widest span, and of a span target | 9 |
| `MIN_STATES` | 3 | states of a trajectory (paper A.6) | 9 |
| `MISSING` | `ModuleNotFoundError`, `ImportError` | `sim_check` errors that mean `sim_unavailable` | 9 |
| `SHRINK, REDUCTIONS` | `2/3`, 2 | sweep interval `[l0, h0] (2/3)^n`, n at most 2 | 9 |
| `SPAN_TOL` | 5 degrees (0.0873 rad) | achieved span meets a span target within this | 9 |
| `STEPS` | 4 | sweep states each way from rest | 9 |
| `VERSION` | 8 | report version: 3 added LiDAR and the full key, 4 see-through, 5 surface split, 6 joints, 7 lids, 8 wheel check | 9 |

## harpor/agent/vlm.py

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `ASTRA_TIMEOUT_S` | 1200 s | Astra's request | 11 |
| `CLAUDE_MAX_TOKENS` | 64000 | Claude's thinking and answer | 11 |
| `client retries` | 2 | `max_retries` of the anthropic client | 11 |
| `EFFORT` | high | default effort of one request | 11 |
| `IMAGE_SIDE` | 1024 px | default long side of `jpeg` | 11 |
| `MAX_TOKENS` | 64000 | Astra's reasoning and answer | 11 |
| `OPENAI_URL` | `https://api.openai.com/v1/responses` | the Responses API endpoint | 11 |
| `OPUS_BETAS` | [`server-side-fallback-2026-07-01`] | the beta of the refusal fallback | 11 |
| `STREAM_TRIES` | 2 | tries of a Claude stream that breaks off | 11 |
| `TIMEOUT_S` | 300 s | one read of Claude's stream | 11 |
| `vlm.ASTRA_TIMEOUT_S` | 1,200 s | wait of Astra's single request | 10 |
| `vlm.EFFORT` | high | default effort of one request | 10 |
| `vlm.IMAGE_SIDE` | 1,024 px | long side of the JPEG of view 0 (quality 90) | 10 |
| `vlm.MAX_TOKENS, vlm.CLAUDE_MAX_TOKENS` | 64,000 | thinking (reasoning) and answer share | 10 |
| `vlm.STREAM_TRIES` | 2 | tries of a Claude stream that breaks off after opening | 10 |
| `vlm.TIMEOUT_S` | 300 s | read timeout of Claude's stream; client max_retries 2 | 10 |

## harpor/agent/wheels.py

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `COVER` | 0.6 (22 of 36 sectors) | sectors that make a cell round | 9 |
| `EXTRA, ELSEWHERE` | 0.08, 0.02 | extra surface and elsewhere share limits | 9 |
| `FIT_TOL` | 0.1 r | outlier distance of the circle and tilt fits | 9 |
| `INNER, R_OUT` | 0.4 r, 1.05 r | hub limit and outer limit | 9 |
| `MIN_VERTICES, SAMPLES` | 50, 20,000 | smallest wheel, surface samples | 9 |
| `NEAR_S, NEAR_D` | 0.04 r, 0.1 r | round-shape window (cells of half that size, 2 cells each way) | 9 |
| `RIM, EDGE` | 0.6 r, 0.1 of the width | elsewhere surface limits | 9 |
| `SECTORS` | 36 | sectors around the axle | 9 |
| `SHORT, RIM_FIT` | 0.9 r, 0.85 r | short sector, start of the tread | 9 |
| `TILT_DEG, OFF_CENTRE` | 5 degrees, 0.05 r | axis tilt and offset limits | 9 |

## harpor/frames.py

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `GLTF_FROM_W` | transpose of `W_FROM_GLTF` | (x, y, z)_W to (x, z, -y)_glTF | 2 and 3 |
| `pixel convention` | centers at integers, pixel (0, 0) covers [-0.5, 0.5]^2 | resize u' = (u + 0.5) s - 0.5 | 2 and 3 |
| `W_FROM_GLTF` | [[1, 0, 0], [0, 0, -1], [0, 1, 0]] | (x, y, z)_W = (x, -z, y)_glTF, Prompt 2 and Blender's stock glTF import; +90 deg about x | 2 and 3 |

## harpor/parts/geometry.py

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `fit_lines max_lines` | 4 | seam lines per seam | 10 |
| `fit_lines min_share` | 0.05 | least share of seam length for another line | 10 |
| `fit_lines pairs, seed` | 400 random pairs (all pairs with 30 edges or fewer), seed 0 | candidate lines, deterministic | 10 |
| `fit_lines tol` | max(2% of the edges' diagonal, half the median edge length) | line tolerance | 10 |

## harpor/parts/joints.py

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `axis unit tolerance` | 1e-6 | axis length must be 1 within this | 10 |
| `axis_rotation threshold` | 1e-9 | 1 + a_x below this gives a half turn about z | 10 |
| `FIXED_DEFAULTS` | origin [0,0,0], axis [1,0,0], lower 0, upper 0 | defaults of a fixed joint | 10 |
| `FULL_TURN_TOL` | 0.01 rad | a revolute range of at least 2 pi − 0.01 is a full turn (no limit in exports) | 10 |
| `KEY` | harpor_joint | extras key of a joint | 10 |
| `TYPES, STATIC, FRAMES, WORLD` | (revolute, prismatic, fixed), (fixed), (W, S), world | joint schema names | 10 |

## harpor/parts/propose.py

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `answer cut` | 4,000 characters | stored `answer` of a VLM proposal | 10 |
| `attempts` | 2 | requests per proposal (one retry with the reason) | 10 |
| `JOINTS` | revolute, prismatic, fixed, unknown | joints of a part list | 10 |
| `MAX_COUNT` | 8 | largest count of identical parts | 10 |
| `MAX_HINT` | 120 characters | cut of axis_hint and of a requirement text | 10 |
| `MAX_NAME` | 40 characters | longest cleaned part name | 10 |
| `MAX_PARTS` | 12 | parts in a list, base included; prompt says at most 11 | 10 |
| `MAX_RANGE` | 720 | largest kept range (degrees, or cm for a slide); range must be above 0 | 10 |
| `TEXT` | revolute "turns about its hinge or axle", prismatic "slides along its track", unknown "moves relative to its parent" | default requirement texts | 10 |

## harpor/parts/render.py

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `parts.render.MAX_SIDE` | 768 px | long side of the face-id maps (uses `crop_intrinsics`) | 2 and 3 |
| `render near` | 1e-6 | a face with a vertex at this depth or less is skipped | 10 |
| `render size limit` | 8 × long side | a face whose projected box reaches this is skipped | 10 |
| `render.MAX_SIDE` | 768 px | long side of each face-index map | 10 |

## harpor/parts/stage.py

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `SPLIT_TIMEOUT_S` | 600 s | split_parts.py run | 8 |

## harpor/parts/vote.py

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `DILATE` | 0.01 | growth of the object mask, share of the map's long side (at least 1 px) | 10 |
| `face in instance` | half of its visible pixels | rule for held faces and base support | 10 |
| `GROW, MIN_GROW` | 0.1, 0.02 | reach growth: of the box extent, at least of the object diagonal | 10 |
| `INSIDE` | 0.5 | share for unions and duplicates in one view | 10 |
| `MAX_COVER` | 0.8 | an instance covering more of the object mask is the whole object, in a view without base mask | 10 |
| `MIN_AREA` | 0.003 | smallest cluster and smallest part, share of the surface | 10 |
| `min_cut scale` | 2^30 / sum of capacities | integer capacities so flows stay below 2^31 (scipy int32) | 10 |
| `MIN_IOU` | 0.5 | least IoU to cluster two instances | 10 |
| `MIN_SHARED` | 0.1 | least shared area (of the smaller instance) to cluster two instances | 10 |
| `PIECE` | 0.1 | a second piece below this share of its part joins a neighbour | 10 |
| `regions cycles` | 5 | most alpha-expansion cycles; a move needs a gain above 1e-9 of the energy | 10 |
| `SEES` | 0.25 | a view sees a cluster well with this share of the best view's pixels | 10 |
| `SMOOTH` | 0.004 | border cost per unit length, times the object diagonal | 10 |
| `WHOLE` | 0.8 | a part instance holding this share of the base mask is the whole object | 10 |

## harpor/physics/align.py

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `cone_deg` | 40 degrees | faces within this angle of the camera's up count as near-horizontal | 11 |
| `down_w` | (0, 1, 0) | the camera's down in W | 11 |
| `LINK_NAME` | `[\w .-]+`, no leading dot | the characters of a link name (`safe_links`) | 11 |
| `normals refits` | 5 | iterations of `up_from_normals` | 11 |
| `plane_deg` | 10 degrees | normals within this angle of the estimate form the dominant plane | 11 |
| `wrapper node` | `gravity_align` | the new root node that holds `T_s_from_w` | 11 |

## harpor/physics/estimate.py

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `bound certainty` | 90 percent | the prompt's confidence for the bounds | 11 |
| `FIELDS` | material, friction, friction_low, friction_high, reason | the answer's fields | 11 |
| `FRICTION_RANGE` | (0.01, 2.0) | allowed friction and bounds | 11 |
| `MAX_VIEWS` | 4 | photos in the estimate grid | 11 |
| `TEXT_FIELDS` | material 200, reason 2000 characters | kept length of each string | 11 |

## harpor/physics/mass.py

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `box inertia` | M/12 (hy^2 + hz^2) per axis | each voxel's own inertia | 11 |

## harpor/physics/material_transfer.py

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `percentile epsilon` | 1e-12 | subtracted in `weighted_percentile` | 11 |
| `resolution` | 64 | voxels on the longest side of the final mesh or link | 11 |

## harpor/physics/mjcf.py

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `--name default` | `object` | model name | 11 |
| `CoACD threshold, seed` | 0.05, 0 | defaults of `convex_parts` | 11 |
| `EFFORT` | 100 N m | motor torque range of a free hinge, the URDF effort | 11 |
| `FREE_TAU` | 100 s | free hinge damping is I divided by this time | 11 |
| `HULL_CACHE` | `HARPOR_HULL_CACHE` | name of the hull cache variable | 11 |
| `joint damping share` | 0.2 | joint damping as a share of kv | 11 |
| `OMEGA` | 2π × 5 rad/s | natural frequency of a joint on its position actuator | 11 |
| `probe angle` | π/2 | probe of an unlimited hinge | 11 |
| `start offset` | 0.005 m | gap between the lowest hull and the floor | 11 |
| `torsional, rolling friction` | 0.005, 0.0001 | second and third friction values of every collision geom and the floor | 11 |
| `touch tolerance` | 0.001 m | distance at which two hulls touch | 11 |
| `visual group, collision group` | 2, 3 | MuJoCo geom groups | 11 |
| `wheel half extent floor` | 0.002 m | smallest half extent of a wheel along its axle | 11 |
| `wheel percentiles` | 98th for the radius, 2nd and 98th for the extent | robust wheel measures | 11 |
| `WHEEL_RADIUS_SHARE` | (0.7, 1.15) | axle height over the lowest point, as a share of the wheel's radius | 11 |
| `WHEEL_ROUND` | 0.1 | roundness tolerance of a raised wheel | 11 |
| `WHEEL_SIDES` | 30 | sides of the prism of a wheel cylinder | 11 |
| `WHEEL_TILT` | 30 degrees | largest axle tilt of a wheel | 11 |
| `WHEEL_TREAD_SHARE` | 0.1 | largest width of a wheel cylinder, as a share of its radius | 11 |

## harpor/physics/mjcf.py, harpor/physics/usd.py

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `visual minimum` | 4 distinct vertices, area 1e-12 m^2 | smaller primitives are skipped | 11 |

## harpor/physics/sim_check.py

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `ANGLE_TOL, DIAG_TOL` | 5 degrees, 0.005 | endpoint tolerance of a hinge, and of a slide as a share of D | 11 |
| `DENSITY` | 1000 kg/m^3 | median density of the stub summary | 11 |
| `FRICTION` | 0.6 | friction of the joint execution and the settling model | 11 |
| `LEG_S, HOLD_S, STATE_S` | 1.0 s, 0.25 s, 0.25 s | ramp, hold and state interval | 11 |
| `NAME` | `object` | model name of the joint execution | 11 |

## harpor/physics/supervise.py

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `camera` | distance 2.5 × extent, at least 0.2 m, azimuth 135, elevation −25 degrees | view of the judge's frames | 11 |
| `clips` | 250 ms per frame, 4 frames per sheet row | GIF timing and contact sheet | 11 |
| `render size` | 400 × 300 px | frame size of the judge's clips | 11 |
| `settling` | 13 states over 3 s | the settling record | 11 |

## harpor/physics/urdf.py

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `URDF limit` | effort 100, velocity 1 | the limit element of a revolute or prismatic joint | 11 |

## harpor/physics/usd.py

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `gravity` | 9.81 m/s^2 along −z | the USD physics scene | 11 |
| `ground` | 20 × 20 × 0.1 m, top at z = 0 | the USD ground box | 11 |
| `lights` | sun 3000, sky 500 | USD light intensities | 11 |
| `restitution` | 0 | the USD physics material; an assumption | 11 |

## harpor/physics/vomp_run.py

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `--config default` | `weights/vomp_1_1/inference.json` | VoMP's configuration, relative to the VoMP clone | 11 |
| `FIELDS` | (`youngs_modulus_pa`, `youngs_modulus`), (`poisson_ratio`, `poisson_ratio`), (`density_kg_m3`, `density`) | summary key and array name of each material value | 11 |
| `voxel edge of VoMP` | `transform_scale / 64` | the edge of VoMP's 64^3 grid | 11 |

## harpor/stage_a/lidar_scale.py

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `VERSIONS` | {"rosbag": 3, "stray": 2} | pool/lidar.json version per source kind; steps.done needs it | 6 |

## harpor/stage_a/part_masks.py

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `overlay` | max side 1,600 px, tint 0.35, font width/60 (at least 12 px), 12 colours, JPEG quality 90 | check images | 10 |
| `part_masks mask_threshold` | 0.5 | pixel threshold of SAM 3 masks | 10 |
| `part_masks threshold` | 0.4 | lowest instance score (detection times presence), CLI `--threshold` | 10 |

## harpor/stage_a/place.py

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `GLB_TURN` | same numbers as `W_FROM_GLTF` | SAM 3D `to_glb` turn z up to y up, V = v @ GLB_TURN; undo v = V @ GLB_TURN.T | 2 and 3 |
| `P3D_TO_CV` | (-1, -1, 1) | PyTorch3D camera (x left, y up) to OpenCV (x right, y down); its own inverse | 2 and 3 |

## harpor/webapp/agent_step.py

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `ARTICULATED_BUDGET_S` | 1,500 s | build round of an articulation (owner, 2026-11-25) | 10 |

## harpor/webapp/estimate_step.py

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `ADDED` | friction, estimate | the summary keys that the stage writes | 11 |
| `AGENTS` | astra, opus, fable | the agents that the stage takes | 11 |
| `attempts` | 2 | one retry after an invalid answer | 11 |
| `COLUMNS` | 2 | columns of the photo grid | 11 |
| `IMAGE_SIDE` | 2048 px | long side of the image sent to the model | 11 |
| `TILE` | 1024 px | each photo fits into this square | 11 |

## harpor/webapp/jobs.py

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `jobs.PARTS` | {"mode": "vlm", "list": [], "confirmed": false} | parts settings of a new job | 10 |

## harpor/webapp/lidar.py

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `WINDOW_S, WINDOW_MAX_S` | 0.05 s, 0.1 s | point window half width bounds (half the scan period between) | 6 |

## harpor/webapp/physics_auto.py

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `band` | 0.02 to 0.12 of the image diagonal | distance from the mask of the support points | 11 |
| `CAMERA_UP` | (0, −1, 0) | view 0's own up in W | 11 |
| `confidence floor` | 30th percentile | lowest DA3 confidence of a support point | 11 |
| `degenerate triple` | cross product norm under 1e-12 | triples that give no plane | 11 |
| `inlier share` | 0.3 | smallest share of points on the plane | 11 |
| `MAX_TILT_DEG` | 45 degrees | largest plane tilt from the reference up | 11 |
| `MAX_TILT_WIDE_DEG` | 75 degrees | largest tilt when the plane holds at least half of the points | 11 |
| `mean-up norm floor` | 1e-6 | `cameras_up` falls back to `CAMERA_UP` below it | 11 |
| `minimum points` | 50 | fewer points give the cameras' up | 11 |
| `object above share` | 0.5 | smallest share of object points on or above the plane | 11 |
| `plane tolerance` | 1% of the median depth | RANSAC inlier distance | 11 |
| `RANSAC iterations` | 3000 | `plane_ransac` triples | 11 |
| `RANSAC sample` | 20000 points, seed 0 | `plane_ransac` subsample | 11 |

## harpor/webapp/rosbag.py

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `LIDAR` | PointCloud2 and CustomMsg of livox_ros_driver, livox_ros_driver2, livox_interfaces | LiDAR message types | 6 |

## harpor/webapp/run.py, jobs.py

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `key format` | `[A-Za-z0-9_-]{1,512}` (`jobs.KEY`) | one word, from the key file line | 2 and 3 |

## harpor/webapp/server.py

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `COOKIE` | `harpor_webapp` | HttpOnly, SameSite=Strict login cookie | 2 and 3 |
| `login token` | `secrets.token_urlsafe(32)` (43 characters) | the URL `?token=` and the cookie value | 2 and 3 |
| `MAX_CALIBRATION` | 64 KB | largest calibration upload (413) | 6 |
| `PART_REASON` | 200 characters | longest reason for a bad part list; quoted values over 40 chars keep 37 + "..." | 10 |
| `server host and port` | `127.0.0.1`, 0 (free port) | defaults of `python -m harpor.webapp` | 2 and 3 |
| `TokenGate.OPEN` | `/help.html`, `/static/style.css` | paths without the cookie | 2 and 3 |

## harpor/webapp/steps.py

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `ADDED` | propose, parts | stages that old job.json files lack; read as pending | 10 |
| `MIN_IOU` | 0.5 | the agent stage skips below this mean mask IoU | 11 |
| `NO_KEY_SKIP` | "turned off: the friction needs the job's model and API key" | skip note of estimate, mjcf, usd and urdf without an agent | 11 |
| `PARTS_AFTER` | propose | stage after which an unconfirmed vlm_edit list pauses the job | 10 |
| `PARTS_MODES` | vlm, vlm_edit, user | who lists the parts | 10 |
| `UNDISTORT_VERSION` | 1 | version of frames/undistort.json | 6 |

## harpor/webapp/stray.py

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `MIN_CONF` | 2 | ARKit high confidence | 6 |

## harpor/webapp/turntable.py

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `web app turntable` | 240 frames, 30 fps, 720 px, 32 samples, 20 deg, 1200 s | values passed to turntable.py | 8 |

## harpor_tool.py

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `client receive chunk` | 65,536 bytes | `recv` size | 8 |

## index.html

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `Object name length` | 60 characters | `maxlength` of the Object name field | 13 |

## jobs.py

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `_last_line window` | 8,192 bytes, cut to 300 characters | failure note | 12 |
| `ACTIVE` | analyzing, queued, running | busy statuses | 12 |
| `BAGS` | `.bag .mcap .db3` | rosbag suffixes | 4 and 5 |
| `BUILD` | extract to package, 19 stages | the build stages | 12 |
| `ID` | `\d{8}-\d{6}-[0-9a-f]{6}` | job id pattern | 12 |
| `KEY` | `[A-Za-z0-9_-]{1,512}` | API key pattern | 12 |
| `last_progress window` | 65,536 bytes | log tail for PROGRESS | 12 |
| `PARTS` | `{mode: vlm, list: [], confirmed: false}` | parts of a new job | 12 |
| `Runner.kill_after_s` | 10.0 s | SIGTERM to SIGKILL after a cancel | 12 |
| `RUNNER_FILE` | `.runner.json` | the holder file | 12 |
| `SLURM_ALIVE` | RUNNING, COMPLETING, CONFIGURING, SUSPENDED, STOPPED, SIGNALING | squeue states of a live server | 12 |
| `STRAY` | `.zip` | Stray Scanner suffix | 4 and 5 |
| `VIDEOS` | `.mp4 .mov .m4v .avi .mkv .webm` | video suffixes | 4 and 5 |

## jobs.py _wait

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `stage poll` | 0.2 s | wait loop | 12 |

## jobs.py ask_provider

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `OpenAI key test` | GET /v1/models, 10 s timeout | key check request | 12 |

## jobs.py check_anthropic_key

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `Anthropic key test` | models.retrieve, 20 s timeout, 1 retry | key check request | 12 |

## jobs.py command_of

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `ps timeout` | 5 s | process command line on macOS | 12 |

## jobs.py holder_alive

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `squeue timeout` | 20 s | Slurm query | 12 |

## jobs.py, run.py

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `shutdown wait` | kill_after_s + 5 = 15 s | wait for stages at exit | 12 |

## lidar.py

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `CACHE_VERSIONS` | {"rosbag": 8, "stray": 7} | samples cache key versions | 6 |
| `CLOCK_TOL_S` | 0.2 s | clock agreement tolerance; part of the read span | 6 |
| `DA3_POINTS` | 60,000 | most DA3 surface points in a cloud | 6 |
| `EDGE_FRAC` | 0.01 | BOUNDARY band as a share of the prepared image diagonal (at least 1 px) | 6 |
| `flags` | IN_MASK 1, BOUNDARY 2, MIXED 4, CONF_MISSING 8, CONF_LOW 16, EXCLUDED 32, OFFSET 64, HIDDEN 128 | bits of the returns' flags | 6 |
| `GEOMETRY_VERSION` | 1 | version of J/lidar/geometry (= lidar_geometry.VERSION) | 6 |
| `READ_S` | 0.4 s | least read span; also the TF gap warning limit | 6 |
| `SCAN_KEEP` | 20,000 | random subset kept per scan while reading | 6 |
| `SCAN_POINTS` | 60,000 | most points of a view's scan in its cloud | 6 |

## lidar_scale.py

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `CAUSES` | per kind: coverage, agreement, spread, range | cause texts of failed checks | 6 |
| `CHECK_RANGE` | 1.25 | colors saturate at r/s 0.8 and 1.25 | 6 |
| `CHECK_SIDE` | 640 px | long side of check images | 6 |
| `CONF_PERCENTILE` | 30 | DA3 conf must reach this percentile of conf in the whole mask | 6 |
| `DISTORTION_MODELS` | plumb_bob, rational_polynomial, equidistant | supported models | 6 |
| `ERODE_FRAC` | 0.01 | mask erosion as a share of the DA3 grid diagonal (at least 1 px) | 6 |
| `ERODE_KEEP` | 0.3 | erosion shrinks while the eroded mask keeps less than this share | 6 |
| `FOLD_MARGIN` | 0.2 | pinhole pre-filter grows the image by this share per side | 6 |
| `FOLD_STEPS` | 4096 | intervals of the distortion curve in fold_limit | 6 |
| `MAX_IQR_REL` | 0.25 | wider IQR of used r over s_i: scattered | 6 |
| `MAX_SPREAD_REL` | 0.08 | largest spread_rel | 6 |
| `MAX_TRANSLATION` | 2.0 m | longer calibration translation: "is it in millimeters?" | 6 |
| `MAX_TRIM_NEAR_REL` | 0.1 | trim drops more below the median r: scattered | 6 |
| `MAX_TRIM_REL` | 0.4 | trim drops more of the valid points: scattered | 6 |
| `MAX_YAML_DEPTH` | 16 | deepest YAML nesting of a calibration | 6 |
| `MIN_POINTS` | 30 | fewer valid points: few_points | 6 |
| `MIN_VIEWS` | 3 | least views with points and used views | 6 |
| `MIN_Z` | 0.1 m | nearer points are dropped by project | 6 |
| `MODEL_ALIASES` | radtan, radial-tangential → plumb_bob; fisheye, kannala_brandt, kannala-brandt → equidistant | model name aliases | 6 |
| `ORTHONORMAL_TOL` | 0.001 | camera_info R accepted as a rotation | 4 and 5 |
| `OUTLIER_MADS` | 3.0 | outlier cut in normal MADs | 6 |
| `OUTLIER_MIN_REL` | 0.05 | smallest outlier cut ln 1.05 | 6 |
| `R_OPT_LINK` | [[0,-1,0],[0,0,-1],[1,0,0]] | optical axes from body axes | 6 |
| `RAY_CHUNK` | 250,000 | ray samples per chunk (487 rays of 513 samples) | 6 |
| `RAY_EDGE_DEG` | 84.0 deg | depth change faster than such a slanted surface is an edge | 6 |
| `RAY_EDGE_REL` | 0.005 | plus this share of the depth (DA3 noise) | 6 |
| `RAY_FIT_PX` | 3.0 px | line fit width around the first crossing | 6 |
| `RAY_MAX_FRONT` | 0.1 | larger front_rel: scattered | 6 |
| `RAY_PASSES` | 3 | most passes of follow_rays | 6 |
| `RAY_SPAN` | 0.25 | ray traced from range/1.25 to range/0.75 | 6 |
| `RAY_STEP_PX` | 0.5 px | mean DA3 px per ray step | 6 |
| `RAY_STEPS` | (64, 512) | least and most steps per ray | 6 |
| `RAY_TOL` | 1e-4 | passes stop when s_i changes less (not in thresholds()) | 6 |
| `S_MIN, S_MAX` | 0.5, 2.0 | accepted range of s | 6 |
| `SCALED` | depth, pointmaps, pointmaps_sam3d | arrays that apply_scale multiplies (and the extrinsics' translation) | 6 |
| `TRIM_MADS` | 3.0 | trim width in normal MADs (1.4826 MAD) | 6 |
| `TRIM_MIN_REL` | 0.02 | smallest trim half width: ln 1.02 (log) or 2% of the median (linear) | 6 |
| `UNPROJECT_STEPS` | 200 | most iterations of unproject | 6 |
| `UNPROJECT_TOL_PX` | 0.01 px | reprojection tolerance of unproject | 6 |
| `WEIGHT_CAP` | 2000 | view weight sqrt(min(points_used, 2000)), capped at the median weight | 6 |
| `ZBUFFER_ABS` | 0.09 m | absolute z-buffer tolerance (3 sigma of range noise) | 6 |
| `ZBUFFER_TOL` | 0.03 | relative z-buffer tolerance | 6 |

## move_faces.py

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `transform agreement` | atol 1e-9 | source and target world matrices | 8 |

## mvsam3d.place

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `depth check samples` | 300,000 | surface samples | 4 and 5 |
| `depth check share` | 2% of the box diagonal | `view0_depth_within_2pct_diag` | 4 and 5 |
| `overlay tint` | red 45% | silhouette in `overlay_<i>.png` | 4 and 5 |

## mvsam3d.py

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `--max-side` | 1024 px | prep output long side at most | 4 and 5 |
| `--process-res` | 504 | DA3 processing resolution | 4 and 5 |
| `--seed` | 42 | MV-SAM3D seed | 4 and 5 |
| `check silhouette size` | 512 px long side | final IoU and overlays | 4 and 5 |
| `DA3_MODEL` | `depth-anything/DA3NESTED-GIANT-LARGE-1.1` | DA3 weights | 4 and 5 |
| `entropy weighting` | alpha 30.0, layer 6, step 0, min weight 0.001; sparse structure layer 9, alpha 30.0, warmup 1 | `run_multi_view` settings | 4 and 5 |
| `fit silhouette size` | 384 px long side | fits | 4 and 5 |
| `fit_pose bounds` | scale 0.5 to 2, shift 0.25 diagonals, rotation 20° | pose fit | 4 and 5 |
| `fit_pose steps` | 0.05, 0.05 diagonals, 5°; floors 0.003, 0.003, 0.3° | pose fit | 4 and 5 |
| `fit_scale search` | 0.7 to 1.3 by 0.05, grown to 0.3 to 3.0, then 0.01 and 0.0025 | scale fit | 4 and 5 |
| `max_evals` | 400 | pose fit evaluations | 4 and 5 |
| `min_gain` | 0.005 | a fit is applied above this IoU gain | 4 and 5 |
| `MV-SAM3D steps` | 50 and 25 | stage 1 and stage 2 inference steps | 4 and 5 |
| `rot_gain` | 0.005 | rotation kept above this IoU gain | 4 and 5 |

## part_cut.py

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `cap UV tolerance` | 1e-9 | `is_cap`: every corner has one UV | 8 |
| `CAP, CANDIDATE, NEW, REST` | 3, 2, 1, 0 | face tag values | 8 |
| `plane tolerance` | 1e-6 of the W box diagonal | inside test of planes | 8 |
| `TAG, SEAM` | `harpor_new`, `harpor_seam` | face tag layer and cut edge layer | 8 |

## part_select.py

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `least normal length` | 1e-12 | `unit_planes` refuses shorter normals | 8 |

## parts.render.face_ids

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `face-id near limit` | z > 1e-6 | faces behind the camera are skipped after `frames.project` | 2 and 3 |

## place.load_mask

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `mask threshold on read` | gray above 127 | object pixels | 4 and 5 |

## place.py

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `GLB_TURN` | `[[1,0,0],[0,0,-1],[0,1,0]]` | canonical z up to glTF y up | 4 and 5 |
| `P3D_TO_CV` | (−1, −1, 1) | PyTorch3D axes to OpenCV axes | 4 and 5 |

## prompts/__init__.py

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `BUDGET` | `The budget is 900 seconds` | articulation budget sentence, replaced by the round's budget | 7 |
| `GUIDANCE` | four lines on rounds, checks, repairs and scale | added to the first prompt with rounds and to repair prompts | 7 |
| `PLAN` | sentence that points to `/work/plan.md` | only in the repair right after a planning round | 7 |

## pyproject.toml

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `pytest options` | `-n auto --dist loadgroup`, testpaths `tests`, pythonpath `.` |  | 2 and 3 |

## render_common.py

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `clay material` | base color 0.6 gray, alpha 1 | `--clay` override | 8 |
| `Cycles samples, seed` | 32, 0 (denoising on) | render settings of reviews | 8 |
| `detail views` | FOV 30 deg, distance 1.1 R / sin 15 deg | close-up cameras | 8 |
| `INPUT_LONG` | 768 px | long side of a cropped input view | 8 |
| `orbit views` | 6, FOV 40 deg, 25 deg up, distance 0.55 D / sin 20 deg | orbit cameras (D = box diagonal) | 8 |
| `PANEL` | 512 px | width of a sheet panel, side of orbit and detail views | 8 |
| `SHEET_MAX_PIXELS` | 2,560,000 (2500 x 32 x 32) | pixel cap of a sheet | 8 |
| `SHEET_MAX_SIDE` | 2048 px | longest side of a sheet | 8 |
| `world color` | gray 0.5 | ambient light of reviews | 8 |

## render_common.py, review.py

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `mask and silhouette threshold` | 0.5 | mask red channel and render alpha | 8 |

## render_common.py, turntable.py

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `sun` | energy 3.0, light along (0.3, 1.0, 0.6) in W | key light | 8 |

## review.py

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `overlay weight` | 0.5 of the render's alpha | overlay of the main render on the photo | 8 |
| `TINTS` | orange, blue, green, magenta | (1.0, 0.3, 0.0), (0.0, 0.45, 1.0), (0.1, 0.75, 0.2), (0.9, 0.1, 0.7) | 8 |

## review.py, review_articulation.py

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `clip range` | 1e-3 D to 1e3 D | camera clip planes | 8 |

## rosbag.image_topics

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `listing progress step` | 0.02 of the bag span | progress callback | 4 and 5 |

## rosbag.py

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `ASPECT_TOL` | 0.01 | aspect ratios that agree for a scaled matrix | 4 and 5 |
| `AXES_TOL_DEG` | 20 deg | tolerance of the camera axes rule from TF | 6 |
| `BYTES` | rgb8 3, bgr8 3, rgba8 4, bgra8 4, mono8 1, mono16 2, bayer_* 1 | bytes per pixel of the readable encodings | 4 and 5 |
| `DEPTH` | 16UC1, 32FC1, 16SC1, 64FC1 | encodings refused as depth or float | 4 and 5 |
| `IMAGE_SEGMENTS` | image, image_raw, image_rect, image_color, image_mono, image_rect_color, image_rect_mono, compressed | segments dropped to find the camera_info topic | 4 and 5 |
| `LIVOX_PACKAGES` | livox_ros_driver, livox_ros_driver2, livox_interfaces | Livox types added to the typestore | 4 and 5 |
| `LIVOX_TAGS` | 0x00, 0x10 | kept values of tag & 0x30 | 6 |
| `MIN_FOCAL` | 0.1 of the long side | fx or fy below this is a placeholder | 4 and 5 |
| `POINT_TIME_S` | 0.5 s | per-point times further from the stamp are not used; caps the read span period | 6 |
| `POINT_TIMES` | t (uint32 ns), time (float32 s), timestamp (float64 abs) | PointCloud2 time fields in order | 6 |
| `RATE_MESSAGES` | 11 | messages that time a LiDAR topic's rate | 6 |
| `TF` | tf2_msgs/msg/TFMessage, tf/msg/tfMessage | TF message types | 6 |
| `TIMEBASE_S` | 0.2 s | Livox timebase further from the header stamp is on another clock | 6 |
| `TYPES` | Image, CompressedImage | camera message types | 4 and 5 |

## run.py

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `ALWAYS` | runs, key_file | flags that every next command repeats | 12 |
| `exit codes` | DONE 0, FAILED 1, BAD 2, WAITS 3, 128 + signal | command results | 12 |
| `KEY_FILES` | astra openai.env, opus and fable anthropic.env | default key files | 12 |
| `LATE_SETTINGS` | calibration, parts, view0 | settings that a started build still takes | 12 |
| `POLL_S` | 0.5 s | watch interval | 12 |

## sam3_masks.py

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `check image` | long side 1600 px, tint 0.4, JPEG quality 90 | `check/<name>.jpg` | 4 and 5 |
| `MODEL` | `facebook/sam3` | SAM 3 weights | 4 and 5 |
| `padding box` | `[0.5, 0.5, 1.0, 1.0]`, label −10 | adds the CLS token | 4 and 5 |
| `SAM 3 thresholds` | score 0.5, mask 0.5 | instance and mask thresholds | 4 and 5 |

## server.py

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `CALIBRATION_SUFFIXES` | .yaml, .yml, .json | accepted calibration suffixes (415) | 6 |
| `COMMANDS` | `export_glb`, `review`, `checkpoint`, `finish`, `set_joint`, `add_part`, `move_faces`, `review_articulation`, `simulate` | commands the tool server accepts | 7 |
| `COOKIE` | `harpor_webapp` | the login cookie (HttpOnly, SameSite=Strict, no expiry, no Secure) | 12 |
| `FREE_FACTOR` | 2.2 for a zip, else 1.2, plus 2 GB | free space an upload needs | 4 and 5 |
| `INSTANCE` | `none`, or numbers of 1 to 3 digits joined by commas | an instance override | 12 |
| `LIDAR_COUNTS` | views, views_with_points, views_used, outliers, scattered, few_points, no_mask, no_samples | counts in lidar_compact | 6 |
| `manual picks` | 2 to 12 frames | manual mode | 4 and 5 |
| `MAX_ARG_CHARS` | 4096 | characters per argument | 7 |
| `MAX_ARGS` | 64 | arguments per request | 7 |
| `MAX_ARGS, MAX_ARG_CHARS, MAX_OUTPUT_CHARS` | 64, 4096, 16384 | request and reply limits | 8 |
| `MAX_CALIBRATION` | 64 << 10 bytes (65,536) | the largest calibration file | 12 |
| `MAX_OUTPUT_CHARS` | 16384 | characters of output returned | 7 |
| `MAX_UPLOAD` | 20 GB | the largest upload | 4 and 5 |
| `message cuts` | 300 characters | calibration parse reason, preview error | 12 |
| `name length` | 1 to 200 characters | upload and calibration names | 12 |
| `OUTPUTS` | 14 paths | the output files that the job route lists | 12 |
| `PART_REASON` | 200 characters | the longest reason for a bad part list | 12 |
| `prompt length` | 1 to 60 characters, one letter or digit | the object noun | 4 and 5 |
| `read_log limit` | 1 << 16 bytes (65,536) | log text per look | 12 |
| `request line limit` | 524,288 bytes | 2 × `MAX_ARGS` × `MAX_ARG_CHARS` | 7 |
| `serve poll interval` | 0.05 s | `serve_forever` poll | 7 |
| `Static names` | `app.js`, `style.css`, `demos.js` | The only names that `GET /static/{name}` serves | 13 |
| `TERM_GRACE_S` | 3.0 s | wait after SIGTERM to a running helper before SIGKILL | 7 |
| `thumbnail cache` | `private, max-age=86400` | Cache-Control of thumbnails | 12 |
| `TokenGate.OPEN` | `/help.html`, `/static/style.css` | Paths that pass without the cookie | 13 |
| `upload name length` | 1 to 200 characters | the `name` query | 4 and 5 |

## server.py content_length

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `Content-Length` | over 15 digits counts as 10^15 | header parse | 12 |

## server.py events

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `SSE ping` | after 15 s without an event | comment line `: ping` | 12 |
| `SSE poll` | 0.5 s | look interval of the stream | 12 |

## server.py main

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `graceful shutdown` | 3 s | uvicorn `timeout_graceful_shutdown` | 12 |
| `login token` | `secrets.token_urlsafe(32)` | new at each start, about 43 characters | 12 |

## server.py part_reason

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `part reason quotes` | over 40 characters become 37 plus `...` | quoted values in the reason | 12 |

## server.py start_job

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `manual picks` | 2 to 12 | manual mode views | 12 |
| `n_views` | 2 to 12, default 6 | auto mode views | 12 |
| `prompt length` | 1 to 60 characters, with an ASCII letter or digit | the object noun | 12 |

## server.py, jobs.py

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `n_views` | 2 to 12, default 6 | auto mode's view count | 4 and 5 |

## setup scripts

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `torch versions` | 2.5.1 cu121 (sam3d, asserted), 2.4.0 cu121 (vomp11, asserted), 2.14.1 (da3), 2.14.1 cu130 (sam3seg) | pinned torch | 2 and 3 |

## setup/common.sh

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `maximum compute capability` | 9.0 | `cuda_arch` stops above it (Blackwell 10.0, 12.0) | 2 and 3 |

## setup/mujoco.sh

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `envs/mujoco pins` | mujoco 4.0.0, coacd 1.0.14, trimesh 5.1.1, usd-core 26.8, numpy 2.4.6, scipy 1.17.1, pillow 12.3.0 | Python 3.11 | 2 and 3 |
| `MuJoCo settle test` | half size 0.05 m, mass 0.5 kg, start z 0.2 m, 1500 steps, tolerance 2e-3 m, no warnings | install verification | 2 and 3 |

## setup/mvsam3d.sh

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `Depth Anything 3 commit` | `3d835ec1a5802d64a8b8b15f817a1ab54809bfe4` | pinned clone | 2 and 3 |
| `MV-SAM3D commit` | `abb04b5e8af5bc33b0265bdf19937e76bbb6bcdd` | pinned clone | 2 and 3 |

## setup/sam3d.sh

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `envs/sam3d additions` | huggingface-hub[cli] < 1.0, anthropic 1.15.0, trimesh 5.1.1 | on top of SAM 3D's default.yml | 2 and 3 |
| `nvdiffrast` | v0.3.3 | texture baking | 2 and 3 |
| `SAM 3D Objects commit` | `f91db411c50efee93d8db7aeb323885650f6f722` | pinned clone | 2 and 3 |

## setup/sam3seg.sh

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `envs/sam3seg pins` | torch 2.14.1, torchvision 0.29.1 (cu130), transformers 5.20.0, scipy 1.18.1, pillow 12.3.0 | Python 3.12 | 2 and 3 |

## setup/vomp11.sh

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `envs/vomp11 pins` | cuda 12.1.1 and 12.1.105 packages, torch 2.4.0, torchvision 0.19.0, xformers 0.0.27.post2, flash-attn 2.5.9.post1, spconv-cu121 2.3.8, kaolin 0.18.0 | Python 3.11 | 2 and 3 |
| `VoMP commit` | `641a22d958054b8f4644aaddd4b1cba2a0d45491` | pinned clone (v1.1) | 2 and 3 |

## setup/web.sh

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `envs/web pins` | fastapi 0.143.2, uvicorn 0.54.0, av 19.0.1, rosbags 0.11.8, anthropic 1.15.0, httpx 0.28.1, trimesh 5.1.1, numpy 2.5.4, scipy 1.18.1, pillow 12.3.0 | Python 3.12 | 2 and 3 |

## site.py

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `MODEL_VIEWER_STYLE` | `'sha256-PXtZZkJMMyc18o/DN1ZEFOJ2qEGq95IQbVaJFMOXOb0='` | CSP hash of the viewer's one style block | 13 |
| `OUT` | `site/` in the repository root | Default output folder | 13 |
| `VENDOR` | SHA-384 of the viewer and its two license texts | Pinned digests of the vendored files | 13 |

## site.py (headers_file)

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `HSTS and vendor cache` | max-age 31536000 | Strict-Transport-Security and the immutable cache of `/static/vendor/*` | 13 |

## split_parts.py

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `face mapping tolerance` | 1e-4 D (centroid box diagonal) | polygon to faces.npz match | 8 |

## split_parts.py, part_cut.py, move_faces.py

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `weld distance` | 1e-6 of the box diagonal | `remove_doubles` distance | 8 |

## start_slurm.sh

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `alive answer` | HTTP 401 on `/api/jobs` | the token gate refuses a request without the cookie | 2 and 3 |
| `answer wait` | 30 rounds of 1 s; curl limit 5 s | alive test | 2 and 3 |
| `log tail` | 20 lines | printed on a failed start | 2 and 3 |
| `start wait` | 90 rounds of 2 s (180 s) | wait for `webapp.json` | 2 and 3 |

## steps.py

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `ADDED` | propose, parts | records that read as pending when missing | 12 |
| `AGENTS` | astra, opus, fable, none | job.json `agent` | 12 |
| `EFFORTS` | low, medium, high, xhigh, max | effort levels | 12 |
| `GEOMETRY_MODES` | off, inspect, sculpt (default inspect) | LiDAR geometry modes | 12 |
| `GPU` | masks, da3, sam3d, vomp, parts, agent, turntable | GPU flag of the page | 12 |
| `KEY_VAR` | `OPENAI_API_KEY` for astra, `ANTHROPIC_API_KEY` for opus and fable | key file line | 12 |
| `KEYED` | agent, estimate | stages that take the key | 12 |
| `MIN_IOU` | 0.5 | agent skipped below this mean mask IoU | 4 and 5 |
| `NAMES` | 21 stages | stage order | 12 |
| `NO_KEY_SKIP` | turned off: the friction needs the job's model and API key | their skip note | 12 |
| `NO_KEY_SKIPPED` | estimate, mjcf, usd, urdf | skipped without an agent | 12 |
| `OPTIONAL` | `{"turntable": "360 video"}` | stages whose failure only warns | 12 |
| `PARTS_AFTER` | propose | the part list stop | 12 |
| `PARTS_MODES` | vlm, vlm_edit, user | who lists the parts | 12 |
| `PROVIDER` | astra OpenAI, opus and fable Anthropic | key provider | 12 |
| `REVIEW_AFTER` | `select` | review pause | 4 and 5 |
| `UNDISTORT_VERSION` | 1 | version of `undistort.json` | 4 and 5 |

## stray.probe

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `depth aspect warning` | 1% | depth and video aspect ratios | 4 and 5 |

## stray.py

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `CHUNK` | 1 MB | streaming chunk | 4 and 5 |
| `DEPTH_UNITS` | 1000 | depth PNGs hold millimetres | 4 and 5 |
| `DIR_MAX` | 64 MB | central directory size at most | 4 and 5 |
| `FILES` | rgb.mp4, odometry.csv, camera_matrix.csv, imu.csv | root files extracted | 4 and 5 |
| `FRAME_FILE` | `depth/` or `confidence/` plus six ASCII digits and `.png` | frame images extracted | 4 and 5 |
| `MAX_CAMERA_MATRIX` | 4096 bytes | `camera_matrix.csv` size at most | 4 and 5 |
| `MAX_DEPTH_PIXELS` | 2^20 | depth image size at most | 4 and 5 |
| `MAX_DISAGREE` | 0.2 | warning when the agreement is under 0.8 | 4 and 5 |
| `MAX_ENTRIES` | 200,000 | zip entries at most | 4 and 5 |
| `MAX_RATIO` | 200 | member size over compressed size at most | 4 and 5 |
| `METHODS` | stored, deflated | compression methods accepted | 4 and 5 |
| `MIN_CONF` | 2 | ARKit high confidence | 4 and 5 |
| `MIN_DEPTH_SHARE` | 0.5 | depth images for at least this share of frames | 4 and 5 |
| `MIN_TILT` | 0.1 | up vector length in the image to vote | 4 and 5 |
| `OPEN` | `{"ignore_editlist": "1"}` | FFmpeg option for `rgb.mp4` | 4 and 5 |
| `ROOT` | `export` | unpacked root under `J/video/stray` | 4 and 5 |
| `TOTAL_FACTOR, TOTAL_SLACK, TOTAL_MAX` | 4, 1 GB, 40 GB | unpacked total at most min(4 × zip + 1 GB, 40 GB) | 4 and 5 |
| `Z_RANGE` | 0.1 to 5.0 m | depth samples kept | 4 and 5 |

## style.css

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `--near, --far` | #2166ac, #b2182b | LiDAR nearer and farther colors, the same in both themes | 13 |
| `Breakpoints` | 600 px phone, 760 px review grid, 900 px log columns and demo body, 1100 px results layout | Layout widths | 13 |
| `Touch target` | 44 px | Least button height on a touch screen | 13 |

## surface.py

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `MAX_IMAGE_PIXELS` | 8192 × 8192 | largest material image that `check_glb` accepts | 7 |

## tests

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `xdist groups` | `agent_controller`, `webapp_demos`, `lidar_geometry` | files kept on one worker | 2 and 3 |

## tests/fake_steps.py

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `BOX_LO, BOX_HI` | (-0.15, -0.2, -0.1), (0.15, 0.0, 0.1) m | synthetic box, world y down, floor y = 0 | 2 and 3 |
| `CUT_Y` | -0.15 m (75% of the box height) | fake parts cut | 2 and 3 |
| `ESTIMATE` | cardboard, friction 0.4 (0.3 to 0.5) | fake model answer | 2 and 3 |
| `fake hinge` | revolute, limits 0 to 1.5 rad, about world -x at the back top edge | fake agent joint | 2 and 3 |
| `fake MJCF` | friction "f 0.005 0.0001", start 5 mm above the floor | rigid box body | 2 and 3 |
| `fake stage sizes` | masks at most 480 px wide, prep 1024 px, DA3 504 px, overlays 512 px, VoMP grid 12^3 |  | 2 and 3 |
| `fake VoMP material` | 600 kg/m^3, 2.0e9 Pa, 0.3 | softwood | 2 and 3 |
| `FAKE_DA3_SCALE` | 0.8 | lidar stage must find 1.25 | 2 and 3 |
| `FOCAL, DELAY` | 0.9 x image width, 0.05 s | fake intrinsics, PROGRESS pace | 2 and 3 |
| `TARGET, RADIUS, HEIGHT, SWEEP, FAR` | (0, -0.1, 0) m, 1.0 m, 0.5 m, 1.5 pi rad, 4.0 m | circling camera and depth limit | 2 and 3 |

## tests/lidar_fixture.py

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `LiDAR fixture box` | 0.36 x 0.18 x 0.24 m, yaw 20 deg | known geometry | 2 and 3 |
| `LiDAR fixture cameras` | 8 views, ring radius 1.0 m, elevation 30 deg, 320 x 240 px, focal 300 px, a ray every 2 px |  | 2 and 3 |
| `LiDAR fixture damage` | offset view 5 by 0.08 m, panel grid 0.02 m, bow 0.020 m, dent 0.025 m (sigma 0.12), shift 0.012 m, see-through 0.30 m |  | 2 and 3 |

## tools.py

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `ADD_PART_TIMEOUT_S` | 180.0 s | one Blender run of `add_part` or `move_faces` | 8 |
| `AXIS_TOLERANCE` | 1e-3 | a set_joint axis this close to unit length is normalized | 8 |
| `CLAUDE_MODEL, FABLE_MODEL` | `claude-opus-5-5`, `claude-fable-5-2` | Claude models | 7 |
| `CODEX_MODEL` | `gpt-6.2-astra` | Codex model | 7 |
| `DEPTH_TOLERANCE` | 0.005 of the object's diagonal | depth below which a sample inside another link does not count (cut faces touch at rest) | 8 |
| `EFFORTS` | low, medium, high, xhigh, max | Claude effort levels | 7 |
| `export report read cap` | 1 MiB (1 << 20) | staged and cached `NNN.json` | 8 |
| `EXPORT_TIMEOUT_S` | 180.0 s | cap of one export, on and off the clock | 7 |
| `MAX_DETAIL_VIEWS` | 4 | detail cameras of `review` | 8 |
| `MAX_EXCLUDED_S` | 600.0 s | off-clock total per round | 7 |
| `MAX_FACES_BYTES` | 64 MiB (64 << 20) | size cap of a `--faces` file | 8 |
| `MAX_HOLE` | 0.2 of the link's box diagonal | largest rim box diagonal of a hole that gets a lid (owner, 2026-11-26) | 8 |
| `MAX_JOINT_ROWS` | 15 | joint rows in set_joint's output | 8 |
| `MAX_LIMITATIONS` | 3 | limitations of `finish` and of `review_note` | 7 |
| `MAX_PLANES` | 6 | planes of one selection (a box) | 8 |
| `MAX_READ_BYTES` | 2 GiB | largest GLB that `check_glb` reads | 7 |
| `MAX_REVIEW_ROWS` | 11 | joint rows in review_articulation's output | 8 |
| `MAX_SIMULATE_ROWS, MAX_SIMULATE_FINDINGS` | 8, 6 | requirement and finding rows in simulate's output | 8 |
| `MAX_TINTS` | 4 | links that one review tints | 8 |
| `OFF_CLOCK` | export 180 s, simulate 270 s | kinds whose time moves the deadline | 7 |
| `ORBIT_AZIMUTHS` | (-45.0, 45.0) degrees | the two orbit views of review_articulation, 25 degrees up | 8 |
| `PRICES Fable 5.2` | 8.00, 40.00, 0.20, 10.00, 16.00 | same order | 7 |
| `PRICES Opus 5 and Opus 4.8` | 5.00, 25.00, 0.50, 6.25, 10.00 | refusal fallbacks of `default`, same order | 7 |
| `PRICES Opus 5.5` | 4.00, 20.00, 0.20, 5.00, 8.00 USD per million tokens | input, output, cache read, 5-minute write, 1-hour write | 7 |
| `RAY` | (1.0, 0.0123, 0.0071) | ray direction of the inside test, near +x (about 50 times faster) | 8 |
| `RECEIPT` | `[ra]\d{3}-[0-9a-f]{12}` | receipt pattern; r for review, a for review_articulation | 8 |
| `record read cap` | 4 MiB (1 << 22) | records of set_joint, add_part, move_faces | 8 |
| `review.json read cap` | 16 MiB (1 << 24) | review output and LiDAR part | 8 |
| `REVIEW_TIMEOUT_S` | 300.0 s | render of `review` and `review_articulation` | 8 |
| `SAMPLES` | 2000 | surface samples per moving link | 8 |
| `SET_JOINT_TIMEOUT_S` | 120.0 s | one Blender run of `set_joint` | 8 |
| `SIMULATE_MIN_S` | 30.0 s | least time for the host check of `simulate` after its export | 8 |
| `SIMULATE_TIMEOUT_S` | 270.0 s | cap of `simulate` with its export, and of its off-clock seconds; stays under Claude's 300 s command limit | 8 |
| `SIMULATE_TIMEOUT_S, SIMULATE_MIN_S` | 270.0 s, 30.0 s | cap of `simulate`, least time of its check | 7 |
| `STATES, MIN_STATES, MAX_STATES` | 3, 2, 5 | `review_articulation --states` default and range | 8 |
| `THIN_TOLERANCE` | 0.25 of a link's thinnest OBB extent | caps a link's tolerance, so a part passing through a thin part is found | 8 |
| `TOKENS` | input, output, cache read, cache creation tokens | usage totals | 7 |
| `VERDICTS` | refinement complete, unchanged, needs_review; articulation articulated, unchanged, needs_review | verdicts of `finish` | 7 |
| `VERDICTS articulation` | articulated, unchanged, needs_review | verdicts of `finish` in an articulation | 8 |
| `VERDICTS refinement` | complete, unchanged, needs_review | verdicts of `finish` in a refinement | 8 |

## turntable.py

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `CRF` | 23 | H.264 quality (preview uses 28) | 12 |
| `ELEVATION_DEG` | 20° | camera angle above the horizontal | 12 |
| `FPS` | 30 | frames per second (8 s video) | 12 |
| `FRAMES` | 240 | frames of the 360 video | 12 |
| `keyframe interval` | 60 frames (2 s) | `g` of the encoder | 12 |
| `RENDER_TIMEOUT_S` | 1200 s | Blender time limit | 12 |
| `SAMPLES` | 32 | Cycles samples per pixel | 12 |
| `SIDE` | 720 px | square frame side | 12 |
| `turntable camera` | FOV 30 deg, distance 1.3 r / tan 15 deg, background gray 0.82 | r = half the box diagonal | 8 |
| `turntable defaults` | frames 180, fps 30, panel 640, samples 32, elevation 0 | ARGS.json defaults | 8 |
| `UPRIGHT_TO_W` | rows (1,0,0,0), (0,0,−1,0), (0,1,0,0), (0,0,0,1) | frame S into the script's W | 12 |

## turntable.py _count

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `render progress` | every 2 s, at most 0.9 | PROGRESS while Blender renders | 12 |

## validate.py

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `MAX_FEEDBACK` | 6000 characters | feedback text in a round prompt | 7 |
| `MIN_STATES` | 3 | trajectory states for a passing requirement in the rank | 7 |

## video.analyze

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `thumbnail JPEG quality` | 80 | thumbnails | 4 and 5 |

## video.candidates

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `candidate bins` | round(2 × duration), clipped to 16 to 32 | one candidate per bin at most | 4 and 5 |
| `candidate exposure range` | luma 30 to 225 | dark or bright frames out | 4 and 5 |
| `candidate sharpness floor` | `rel` ≥ 0.6 | blurred frames out | 4 and 5 |
| `central share of a bin` | 60% | candidates never adjacent | 4 and 5 |

## video.extract

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `pool PNG compression` | level 1 | pool frames | 4 and 5 |

## video.frame_stats

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `clip thresholds` | gray ≥ 250 and ≤ 5 | clipped pixels | 4 and 5 |

## video.py

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `HDR` | 18 gives HLG, 16 gives PQ | color transfer to HDR name | 4 and 5 |
| `MAX_THUMBS` | 600 | thumbnails for every frame up to this count | 4 and 5 |
| `METRIC_WIDTH` | 960 px | analysis decode width | 4 and 5 |
| `preview keyframe interval` | 2 s | `g` = round(2 × fps) | 4 and 5 |
| `PREVIEW_CODEC, PREVIEW_OPTIONS` | libx264, crf 28, preset veryfast | preview encoder | 4 and 5 |
| `PREVIEW_FPS` | 15 fps, 1% leeway | preview mean rate at most | 4 and 5 |
| `PREVIEW_GAP` | 180 ticks, 2 ms | minimum spacing of kept preview frames | 4 and 5 |
| `PREVIEW_SIDE` | 640 px | preview long side at most | 4 and 5 |
| `PREVIEW_TB` | `Fraction(1, 90000)` s | preview time base | 4 and 5 |
| `THUMB_SIDE` | 320 px | thumbnail and topic preview long side | 4 and 5 |

## video.relative

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `sharpness window` | 0.5 s each side | median for `rel` | 4 and 5 |

## video.snap

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `snap window` | 0.25 s | manual picks move to the sharpest frame | 4 and 5 |

## video.topics

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `topic preview JPEG quality` | 85 | topic previews | 4 and 5 |

## views.consistency

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `consistency budget` | 100,000 points | thinning | 4 and 5 |
| `consistency mask growth` | 2% of the image diagonal | grown masks | 4 and 5 |

## views.footprint

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `footprint` | angles 0 to 89, percentiles 1 and 99, about 20,000 points | smallest rectangle | 4 and 5 |

## views.kcenter

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `k-center swap gain` | 1° | radius drop for a swap | 4 and 5 |

## views.py

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `FACE_ON_DEG` | 25° | face-on view | 4 and 5 |
| `LONG_FOOTPRINT` | 1.2 | footprint ratio of a long object | 4 and 5 |
| `MAX_GAP_DEG` | 120° | wider camera gap turns the long-object rule off | 4 and 5 |
| `MIN_AREA` | 0.01 | smaller masks are `small` | 4 and 5 |
| `MIN_CONSISTENCY` | 0.5 | lower is `inconsistent` | 4 and 5 |
| `MIN_CORNER_VIEWS` | 4 | views that must remain after the long-object rule | 4 and 5 |
| `MIN_SPACING_DEG` | 15° | closest pair with a free pick | 4 and 5 |

## views.quality

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `quality area` | full at 5% of the image | area term | 4 and 5 |
| `quality clipping` | 0.5 above 2% of mask pixels clipped | clipped term | 4 and 5 |
| `quality sharpness` | full at `rel` 0.9 | sharp term | 4 and 5 |

## views.select

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `inconsistent share` | more than a third fails | auto mode exit code 2 | 4 and 5 |

## views.thin

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `spacing floor` | 3 views | k-center with one fewer stops here | 4 and 5 |

## views.truncated

| Name | Value | Meaning | Ch. |
|---|---|---|---|
| `truncation border` | 2 px | mask touches the border | 4 and 5 |
