# Facts of agent E: Stage B, the agent session

S is the agent session folder `J/agent/s`. Paths are relative to J or to S.

## Files

| Path | Written by | Read by | Content |
|---|---|---|---|
| `J/agent/s/` | `controller.prepare_session` | controller, helpers, `steps.agent_glb` | the session folder S; deleted and made again at each try of the stage |
| `J/agent/result.json` | `agent_step.run` | web app, `steps.agent_glb`, `steps.skip`, packaging | `S/result.json` with every API key replaced by `[redacted API key]` and every non-finite number as null |
| `J/agent/evidence.json` | `agent_step.publish_evidence` (in a `finally`) | web app, `results.zip` | `S/control/evidence.json`, scrubbed and finite; absent for a session without rounds |
| `S/original.glb` | `prepare_session` | `check_size`, `select_deliverable`, `validate.check`, `surface.compare`, `evidence.diagonal`, `tools.finish` | the controller's copy of `J/run/posed.glb` or `J/run/parts.glb`; no agent container sees it |
| `S/result.json` | `run_session`, then `run_container_session` (adds `key_found_in`) | `agent_step` | the result record (keys in the chapter) |
| `S/control/agent.json` | `prepare_session` | `agent_info`, `run_container_session` | `{agent, model, effort}` |
| `S/control/manifest.json` | `prepare_session` | `session_mode`, `make_previews`, `tools.manifest`, `evidence.build` | copy of the input manifest |
| `S/control/parts.json` | `prepare_session` | `validate.requirements`, `evidence.build` | copy of `J/run/parts.json` (articulation only) |
| `S/control/rounds.json` | `prepare_session(rounds=True)` | `has_rounds` | `{"max_builds": 3}`; its presence turns the rounds on |
| `S/control/events.jsonl` | `tools.log_event` (helpers), `run_round` | controller, helpers, `claude_agent` | one JSON event per line with `time` and `event` |
| `S/control/budget.json` | `tools.start_budget` (from `run_agent`) | `tools.time_left`, `tools._extend_budget` | `{started_at, budget_s}` of the current round |
| `S/control/candidate.log` | `build_candidate` | people | Blender log of `make_candidate.py` |
| `S/control/previews.log` | `make_previews` | people | Blender log of the previews, and a failed LiDAR baseline |
| `S/control/exports/NNN.glb`, `NNN.json` | `tools.export_glb` | `review`, `simulate`, `review_articulation` | the host's copy of each export and its report |
| `S/control/staging/` | helper Blender (`export_glb.py`) | `tools.export_glb` | where Blender writes an export first |
| `S/control/candidates/vNN/candidate.glb` | `store_candidate` | `validate.check`, `ranking`, `select_candidate`, `steps.agent_glb` | read-only copy (mode 0444) of a round's pick |
| `S/control/candidates/vNN/report.json` | `store_candidate`, `check_round` | `stored_candidates`, `evidence` | `{version, round, kind, glb, from, sha256, source, agent_verdict, reason, limitations, report}` |
| `S/control/evidence.json` | `evidence.write` (after every round, and with the choice) | `agent_step.publish_evidence` | evidence version 4 (keys in the chapter) |
| `S/control/validate/`, `ranges.json`, `hulls/`, `lidar/`, `physics/`, `physics_checks/` | `validate`, `lidar_geometry`, `physics_review` | the host's checks | described by agent G |
| `S/work/AGENTS.md` | `prepare_session`, `start_round` | Codex CLI | the Codex manual (Codex sessions only) |
| `S/work/input/manifest.json` | `prepare_session` | agent, helpers | the input manifest |
| `S/work/input/images/NNN.ext` | `prepare_session` | agent, `review.py` | photo of view NNN (three digits, source suffix) |
| `S/work/input/masks/NNN.ext` | `prepare_session` | agent, `review.py`, `lidar_geometry` | mask of view NNN |
| `S/work/input/parts.json` | `prepare_session` | agent | the part list (articulation) |
| `S/work/input/physics.json` | `physics_review.prepare` | agent | VoMP properties on the input mesh (articulation with the judge) |
| `S/work/input/lidar/` | `lidar_geometry.freeze` | agent, `lidar_sculpt` | fitting returns and a small manifest |
| `S/work/original/original.glb` | `prepare_session` | agent, `make_candidate.py`, `make_previews` | the agent's writable copy of the original |
| `S/work/original/previews/` | `make_previews`, `lidar_geometry.baseline` | agent | renders under each input camera and 6 orbit views, `sheet.png`, `lidar/` |
| `S/work/original/previews/args.json` | `make_previews` | `review.py` | temporary arguments, removed after the render |
| `S/work/candidate.blend` | `build_candidate`, the agent, helpers | helpers | the scene that the helpers export |
| `S/work/run_budget.json` | `tools.write_budget` | the agent | the agent's view of the deadline; the controller never reads it |
| `S/work/finish.json` | `tools.finish` | the agent | copy of the hand-off; never trusted |
| `S/work/evidence/round_NN.json` | `check_round` | the next agent | the round's report |
| `S/work/plan.md` | the agent in a planning round | the next agent | the plan |
| `S/session/prompt.txt` | `prepare_session`, `physics_review.prepare` (appends), `start_round` | Codex (standard input), `claude_agent` | the round's prompt |
| `S/session/stderr.log` | `run_agent` | people | the agent's standard error |
| `S/session/codex.jsonl` | Codex (`--json` on standard output) | `shell_commands`, `network_commands` | Codex event log |
| `S/session/last_message.txt` | Codex (`-o`) | people | Codex's last message |
| `S/session/codex_home/config.toml` | `prepare_session`, `start_round` | Codex (`CODEX_HOME`) | copy of `harpor/agent/codex/config.toml` |
| `S/session/claude.jsonl` | `claude_agent.Log` | `claude_usage`, `shell_commands` | Claude log: `start`, `request`, `retry`, `response`, `tool_result`, `end` lines |
| `S/session/claude_stdout.log` | `claude_agent` standard output | people | short trace of turns, blocks and tool results |
| `S/session/system.md` | `prepare_session` | people | copy of `harpor/agent/claude/SYSTEM.md`, the record |
| `S/session/rounds/NN/` | `start_round` | `round_logs` | logs and prompt of earlier round NN |
| `$TMPDIR/harpor-XXXX/tools.sock` | `ToolServer` | `harpor_tool.py` | the tool server's Unix socket; folder from `tempfile.mkdtemp`, removed after the session |

## Environment variables

| Name | Default | Read by | Meaning |
|---|---|---|---|
| `HARPOR_TOOL_SOCKET` | `/opt/harpor-agent/sock/tools.sock` | `harpor_tool.py` | the tool server's socket in the container; set by the controller |
| `PREPEND_PATH` | `/opt/harpor-agent/bin`, set by the controller | Apptainer | puts the helper client first on `PATH` |
| `CODEX_HOME` | `/session/codex_home`, set by the controller | Codex CLI | folder of `config.toml` |
| `CODEX_API_KEY` | copied from `OPENAI_API_KEY` by the key wrapper | Codex CLI | the only variable from which `codex exec` reads its key |
| `OPENAI_API_KEY` | from the key file | key wrapper, `controller.read_keys` | key of the `astra` agent |
| `ANTHROPIC_API_KEY` | from the key file | `claude_agent.read_key`, `controller.read_keys` | key of the `opus` and `fable` agents |
| `HARPOR_WORK` | `/work`; the tool server sets `S/work` | `tools.main` | the work folder of the helpers |
| `HARPOR_CONTROL` | `HARPOR_WORK/../control`; the tool server sets `S/control` | `tools.main` | the control folder of the helpers |
| `HARPOR_BLENDER` | `blender`; the tool server sets the helper Blender command | `tools.main` | Blender command, split like a shell line |
| `PYTHONPATH` | the repository, set by the tool server | python | import path of the helpers |
| `PYTHONSAFEPATH` | `1`, set by the tool server | python | keeps the starting folder off `sys.path` |
| `HARPOR_HOST_DATA` | unset | `controller._docker_source` | the host path of the data folder, inside HARPOR's docker container |
| `HARPOR_DATA` | `/data` | `controller._docker_source` | the data folder inside HARPOR's docker container |
| `HARPOR_SANDBOX` | `docker:<image>` in HARPOR's docker image | web app configuration | the sandbox that the runner passes as `--sif` |
| `HARPOR_MUJOCO` | unset; the runner sets `$G/envs/mujoco/bin/python` for articulated jobs | `agent_step.check_mujoco`, `validate` | the python of `envs/mujoco` |
| `HOME`, `TMPDIR` | `/tmp`, set in each docker sandbox | the sandbox | home and temporary folder in a docker container |
| `TMPDIR` (host) | the system's | `tempfile.mkdtemp` in `run_container_session` | parent of the socket folder; in the docker image it is in the data folder |
| `BASH_ENV`, `ENV` | removed | `ContainerShell.environment` | never passed to the Claude shell |
| `ANTHROPIC_*`, `OPENAI_*`, `CODEX_*` | removed | `ContainerShell.environment` | never passed to the Claude shell |
| `HARPOR_FAKE_GLB_SCENE` | unset | `fake_agent` | tests: the fake Blender keeps the scene as a GLB |
| `HARPOR_FAKE_SIM` | `{}` | `fake_agent.fake_sim` | tests: per link a finding code, or `{"error": text}` |

## Private files and folders

| Path | Mode | Content |
|---|---|---|
| `/dev/shm/harpor-webapp-<uid>/` | 0700 | folder of the stage's key file (system temporary folder on macOS) |
| `/dev/shm/harpor-webapp-<uid>/<job_id>.env` | 0600 | `OPENAI_API_KEY=` (astra) or `ANTHROPIC_API_KEY=` (opus, fable); written for the stage, deleted when it ends |
| `~/.config/harpor/openai.env` | 0600 | key file for Codex runs by hand (README note 5); values without spaces or quotes |
| `S/control/` | default | host-only folder; no agent container mounts it |
| `S/control/candidates/vNN/candidate.glb` | 0444 | read-only stored candidate |
| `S/work/checkpoints/NNN-<receipt>.glb` | 0444 | read-only checkpoint, written by the `checkpoint` helper |
| `S/control/physics/config.json` | default | judge settings; holds the key file's path, not the key |

## Constants

| Name | Value | File | Meaning |
|---|---|---|---|
| `BUDGET_S` | 900.0 s | `controller.py` | a build round's budget; the paper's 600 s ran out in every GPT-6.2-Astra build of 2026-11-21 |
| `BUDGET_S` | 900.0 s | `agent_step.py` | a refinement's build round (equal to the controller's) |
| `ARTICULATED_BUDGET_S` | 1500.0 s | `agent_step.py` | an articulation's build round; chosen 2026-11-25 after chair runs of 1,031 and 1,152 s |
| `MAX_BUILDS` | 3 | `controller.py` | builds and repairs per session (paper A.4) |
| `REPAIR_BUDGET_S` | 450.0 s | `controller.py` | a repair round's budget |
| `ROUND_BUDGET_S` | repair 450.0 s, replan 300.0 s | `controller.py` | budgets of later rounds |
| `MODES` | `refinement`, `articulation` | `controller.py` | session modes |
| `ROUND_FILES` | `codex.jsonl`, `claude.jsonl`, `stderr.log`, `claude_stdout.log`, `last_message.txt`, `prompt.txt` | `controller.py` | files that `start_round` moves to `session/rounds/NN/` |
| `FINDING_KEYS` | `code`, `requirement`, `link`, `measured`, `expected` | `controller.py` | the keys of a finding in `result.json` rounds |
| `OUTCOMES` | `pass`, `fail`, `inconclusive`, `unassessed` | `controller.py` | requirement outcomes |
| `RANK` | round outcome pass, required requirements passing, LiDAR regions resolved, LiDAR gain, source not an export, version | `controller.py` | rank terms of a stored candidate, in order |
| `CODEX_ENV` | `CODEX_HOME=/session/codex_home` | `controller.py` | Codex container variable |
| `HELPER_ENV` | `HARPOR_TOOL_SOCKET`, `PREPEND_PATH` | `controller.py` | variables of both agent containers |
| `CLAUDE_EFFORT` | `xhigh` | `controller.py` | default effort of the claude agent |
| `LOGS` | codex `codex.jsonl`, claude `claude.jsonl` | `controller.py` | each agent's log in `S/session` |
| `CONTAINER` | `apptainer exec --nv --containall --no-mount bind-paths` | `controller.py` | start of every Apptainer command |
| `DNS_FILES` | `/etc/resolv.conf`, `/etc/hosts` | `controller.py` | bound read-only in the Codex container only |
| `DOCKER` | `docker:` | `controller.py` | prefix of a docker sandbox name |
| `DOCKER_RUN` | `docker run --rm --init --entrypoint= --gpus all --label harpor.sandbox=1` | `controller.py` | start of every docker sandbox command |
| `NETWORK` | regular expression of package installs, downloads, git fetches and Python HTTP calls | `controller.py` | flags shell commands that look like network use |
| `SIZE_RATIO` | (0.5, 2.0) | `controller.py` | a GLB whose every box side shrank below 0.5 or grew past 2.0 times is not delivered |
| size thin side | 1% of the longest original side | `controller.py` (`check_size`) | sides below this are left out of the size test |
| `CODEX_EXIT` | 0 success, 1 error_or_interrupted, 130 cancelled, 143 terminated | `controller.py` | names of Codex exit codes |
| `CLAUDE_EXIT` | 0 ended, 2 refusal, 3 api_error, 130 interrupted | `controller.py` | names of Claude exit codes |
| `KEY_NAMES` | `OPENAI_API_KEY`, `ANTHROPIC_API_KEY` | `controller.py` | key lines that `read_keys` reads |
| `CODEX_KEY_WRAPPER` | `sh -c 'export CODEX_API_KEY="$OPENAI_API_KEY"; unset OPENAI_API_KEY; exec "$@"' codex` | `controller.py` | moves the key into the variable that Codex reads |
| `LIDAR_WORSE` | the host's LiDAR check found it worse than the original on reserved returns | `controller.py` | reason of an ineligible candidate |
| `run_agent` defaults | `poll_s` 0.5 s, `kill_after_s` 5.0 s, `finish_wait_s` 3.0 s | `controller.py` | watchdog poll, grace before SIGKILL, wait after `finish` |
| Blender timeouts | 300 s | `controller.py` (`make_previews`, `build_candidate`) | each job before the clock |
| `find_key` chunk | 50 MiB | `controller.py` | read size of the key search |
| minimum key length | 16 characters | `controller.py` (`find_key`) | shorter keys are not searched |
| `network_commands` limit | 5 commands, 200 characters each | `controller.py` | size of `result.json` `network_commands` |
| `COMMANDS` | `export_glb`, `review`, `checkpoint`, `finish`, `set_joint`, `add_part`, `move_faces`, `review_articulation`, `simulate` | `server.py` | commands the tool server accepts |
| `MAX_ARGS` | 64 | `server.py` | arguments per request |
| `MAX_ARG_CHARS` | 4096 | `server.py` | characters per argument |
| `MAX_OUTPUT_CHARS` | 16384 | `server.py` | characters of output returned |
| request line limit | 524,288 bytes | `server.py` | 2 × `MAX_ARGS` × `MAX_ARG_CHARS` |
| `TERM_GRACE_S` | 3.0 s | `server.py` | wait after SIGTERM to a running helper before SIGKILL |
| serve poll interval | 0.05 s | `server.py` | `serve_forever` poll |
| `MAX_TOKENS` | 64000 | `claude_agent.py` | output tokens per request |
| `BETAS` | `server-side-fallback-2026-07-01` | `claude_agent.py` | beta of the refusal fallback |
| `MAX_RETRIES` | 4 | `claude_agent.py` | SDK retries of connection errors, 408, 409, 429, 5xx |
| `JSON_RETRIES` | 2 | `claude_agent.py` | re-issues of a turn whose tool input did not parse |
| `STREAM_RETRIES` | 3 | `claude_agent.py` | re-issues of a stream that broke off |
| `RETRY_BACKOFF_S` | 2.0 s, doubled each time | `claude_agent.py` | wait before a stream re-issue |
| `RETRY_TYPES` | `rate_limit_error`, `api_error`, `overloaded_error` | `claude_agent.py` | retryable error events |
| `MAX_PAUSE_TURNS` | 5 | `claude_agent.py` | `pause_turn` continuations in a row |
| `COMMAND_TIMEOUT_S` | 300.0 s | `claude_agent.py` | time per bash command |
| `POLL_S`, `DRAIN_S` | 0.5 s, 0.5 s | `claude_agent.py` | shell liveness poll, drain after an exit |
| `MAX_OUTPUT_CHARS`, `HEAD_CHARS` | 30000, 2000 | `claude_agent.py` | bash output cap and kept head |
| `MAX_VIEW_CHARS` | 30000 | `claude_agent.py` | text editor output cap |
| `MAX_IMAGE_SIDE` | 2576 px | `claude_agent.py` | long side of an image sent to the model |
| `MAX_IMAGE_B64` | 2,500,000 | `claude_agent.py` | base64 bytes of an image sent as it is or as PNG |
| `JPEG_QUALITIES` | 92, 80, 70 | `claude_agent.py` | JPEG qualities tried in order |
| `API_IMAGE_BYTES` | 3,750,000 | `claude_agent.py` | largest image; its base64 stays under 5 MB |
| `IMAGE_BUDGET_BYTES` | 24,000,000 | `claude_agent.py` | base64 bytes of all images of a session (request limit 32 MB) |
| `MAX_IMAGES` | 100 | `claude_agent.py` | images per session |
| `MAX_READ_BYTES` | 64 MiB | `claude_agent.py` | largest file that the editor or `view_image` reads |
| `LOG_OUTPUT_CHARS` | 4000 | `claude_agent.py` | tool output kept in a `tool_result` log line |
| `KEEP_HEAD`, `KEEP_TAIL`, `TRIM_AT` | 8 KiB, 256 KiB, 1 MiB | `claude_agent.py` | in-memory trim of running command output |
| `EXIT` | ended 0, refusal 2, api_error 3, interrupted 130 | `claude_agent.py` | exit codes; 1 for any other error |
| `DROP_ENV`, `DROP_PREFIXES` | `BASH_ENV`, `ENV`; `ANTHROPIC_`, `OPENAI_`, `CODEX_` | `claude_agent.py` | variables never passed to the host shell |
| editor listing depth | 2 levels | `claude_agent.py` | folder view of the text editor |
| `CODEX_MODEL` | `gpt-6.2-astra` | `tools.py` | Codex model |
| `CLAUDE_MODEL`, `FABLE_MODEL` | `claude-opus-5-5`, `claude-fable-5-2` | `tools.py` | Claude models |
| `EFFORTS` | low, medium, high, xhigh, max | `tools.py` | Claude effort levels |
| `TOKENS` | input, output, cache read, cache creation tokens | `tools.py` | usage totals |
| `PRICES` Opus 5.5 | 4.00, 20.00, 0.20, 5.00, 8.00 USD per million tokens | `tools.py` | input, output, cache read, 5-minute write, 1-hour write |
| `PRICES` Fable 5.2 | 8.00, 40.00, 0.20, 10.00, 16.00 | `tools.py` | same order |
| `PRICES` Opus 5 and Opus 4.8 | 5.00, 25.00, 0.50, 6.25, 10.00 | `tools.py` | refusal fallbacks of `default`, same order |
| `EXPORT_TIMEOUT_S` | 180.0 s | `tools.py` | cap of one export, on and off the clock |
| `SIMULATE_TIMEOUT_S`, `SIMULATE_MIN_S` | 270.0 s, 30.0 s | `tools.py` | cap of `simulate`, least time of its check |
| `OFF_CLOCK` | export 180 s, simulate 270 s | `tools.py` | kinds whose time moves the deadline |
| `MAX_EXCLUDED_S` | 600.0 s | `tools.py` | off-clock total per round |
| `VERDICTS` | refinement complete, unchanged, needs_review; articulation articulated, unchanged, needs_review | `tools.py` | verdicts of `finish` |
| `MAX_LIMITATIONS` | 3 | `tools.py` | limitations of `finish` and of `review_note` |
| `MAX_READ_BYTES` | 2 GiB | `tools.py` | largest GLB that `check_glb` reads |
| `REDACTED` | `[redacted API key]` | `agent_step.py` | replacement of a key in `J/agent` files |
| `AGENTS` | astra codex, opus claude, fable claude | `agent_step.py` | web app agent to controller agent |
| `EFFORT` | opus xhigh, fable high | `agent_step.py` | default Claude effort per model |
| `MIN_IOU` | 0.5 | `steps.py` | mean mask IoU below which the agent stage is skipped |
| `MAX_IMAGE_PIXELS` | 8192 × 8192 | `surface.py` | largest material image that `check_glb` accepts |
| `MAX_FEEDBACK` | 6000 characters | `validate.py` | feedback text in a round prompt |
| `MIN_STATES` | 3 | `validate.py` | trajectory states for a passing requirement in the rank |
| evidence `version` | 4 | `evidence.py` | version of `control/evidence.json` |
| `GUIDANCE` | four lines on rounds, checks, repairs and scale | `prompts/__init__.py` | added to the first prompt with rounds and to repair prompts |
| `BUDGET` | `The budget is 900 seconds` | `prompts/__init__.py` | articulation budget sentence, replaced by the round's budget |
| `PLAN` | sentence that points to `/work/plan.md` | `prompts/__init__.py` | only in the repair right after a planning round |
| docker guard name | `harpor-` and 12 hexadecimal characters | `docker_guard.py` | container name |
| docker guard remove timeout | 120 s | `docker_guard.py` | timeout of `docker rm -f NAME` |

## Commands

| Command | Runs in | What it does |
|---|---|---|
| `python -m harpor.webapp.agent_step --job J --sif S --key-file F [--agent A] [--lidar-geometry M] [--effort E]` | host, `envs/sam3d` | the agent stage of a web app job |
| `python -m harpor.agent.claude_agent ROOT --sif S --sock-dir D --key-file F [--effort E] [--model M] [--shell host]` | host, the controller's interpreter | the Claude loop of one round |
| `codex exec --dangerously-bypass-approvals-and-sandbox --skip-git-repo-check --strict-config -C /work -m gpt-6.2-astra ...` | Codex container | the Codex agent of one round, prompt on standard input |
| `apptainer exec --nv --containall --no-mount bind-paths [--net --network none] --bind ... SIF CMD` | host | an Apptainer sandbox container |
| `python harpor/agent/docker_guard.py docker run [options] IMAGE [CMD]` | host or HARPOR's container | a docker sandbox container that ends with its `docker run` |
| `python -m harpor.agent.tools CMD ...` | host, started by the tool server | one helper command |
| `export_glb`, `review`, `checkpoint`, `finish`, `set_joint`, `add_part`, `move_faces`, `review_articulation`, `simulate` | agent container | client scripts that call the tool server through `harpor_tool.py` |
| `lidar_sculpt --receipt ID --patch L1 --op plane` | agent container | one LiDAR edit in the agent's Blender (sculpt mode) |
| `bash --noprofile --norc` | Claude shell container | the persistent shell of the `bash` tool |
| `blender -b --factory-startup --python-exit-code 1 --python make_candidate.py -- ORIGINAL CANDIDATE` | helper Blender container | builds `candidate.blend` before the clock |
| `python -m harpor.agent.fake_agent SCRIPT.json` | tests | scripted stand-in for the agent |
| `python -m harpor.agent.fake_agent --blender ...` | tests | stand-in for Blender |
| `python -m harpor.agent.fake_agent --sim ...` | tests | stand-in for the python of `envs/mujoco` |

## Terms

| Term | Meaning |
|---|---|
| session folder (S) | `J/agent/s`, prepared by `prepare_session` |
| refinement | session mode that repairs `posed.glb` |
| articulation | session mode that gives the parts of `parts.glb` their joints |
| round | one agent process with its own tool server, budget and deadline |
| build round | the first round of a session |
| repair round | a later round that fixes the findings of the last check (450 s) |
| planning round (`replan`) | an articulation round of 300 s that only writes `plan.md`; every helper is refused |
| tool server | the host-side Unix socket server that runs the helper commands |
| helper commands | the commands that the agent calls by name; all but `lidar_sculpt` run on the host |
| events log | `S/control/events.jsonl`, the trusted record of what the helpers did |
| off-clock time | export and `simulate` time, which moves the deadline (at most 600 s per round) |
| watchdog | the loop in `run_agent` that stops the agent at the deadline or 3 s after `finish` |
| pick | one round's GLB from the fallback order |
| fallback order | `finish` GLB, newest valid checkpoint, newest valid export, unchanged original |
| stored candidate | a version in `S/control/candidates/vNN` |
| eligible | a stored candidate that is intact, valid, of the right size and not LiDAR-worse |
| deliverable | the GLB that the session hands to physics |
| `fallback_original` | the source and verdict of the unchanged original as deliverable |
| receipt | the ID of a review (`r...`) or articulation review (`a...`) |
| scope | `structural`, `local` or `none`: what kind of round can fix a check's findings |
| key wrapper | the shell in the Codex container that copies `OPENAI_API_KEY` to `CODEX_API_KEY` |
| refusal fallback | the API's server-side handover of a declined turn to a fallback model |
| image budget | 100 images and 24 MB of base64 per Claude session |
| scrub | replacing each API key with `[redacted API key]` in a result or evidence file |
| guardian | the process of `docker_guard.py` that removes a docker container after its `docker run` ends |
| sibling container | a docker sandbox container started from HARPOR's own container through the host's docker socket |

## README and code differences

- README note 5, line 611-614: the rank is "the round passed, the GLB did not come from an export, and then the later version". The code ranks by six terms, with required requirements passing and two LiDAR terms between them (`controller.py:92-93`, `controller.py:972-979`). README note 10 (line 2189-2190) lists them correctly.
- README note 5, line 611: a candidate is eligible when its sha256 holds and it passes `check_glb` and `check_size`. The code also makes a candidate ineligible when its LiDAR check found it worse in sculpt mode (`controller.py:982-996`).
- README note 5, line 545: "There is one prompt, the paper's refinement prompt". The code has four prompt files: refinement, articulation, repair and replan (`prompts/__init__.py:7`, `prompts/__init__.py:20`).
- README note 5, line 627-629: evidence holds `version`, `object`, `diagonal_m`, `candidates`, `rounds` and `selected`. The code also writes `requirements` and `lidar` (`evidence.py:127-130`).
- README note 5, line 622: round findings keep "only code, measured and expected". The code keeps `code`, `requirement`, `link`, `measured` and `expected` (`controller.py:86`, `controller.py:941`).
- README note 5, line 577-585: the round kinds are build (900 s) and repair (450 s), with at most 1,800 s. The code adds the planning round of 300 s (`controller.py:81`, `controller.py:748-761`) and an articulation build of 1,500 s (`agent_step.py:74`). An articulation can use 2,700 s.
- README note 5, line 849: B in the time-left line is "900 s for a build, 450 s for a repair". An articulation build has 1,500 s and a planning round 300 s (`agent_step.py:74`, `controller.py:81`, `tools.py:331-334`).
- README note 5, line 591-592: "An unchanged pick is stored". In an articulation the code does not store an `unchanged` pick (`controller.py:827-828`).
- README note 5, line 596-597: `not_finished` when the verdict is not `complete` or `unchanged`. In an articulation only `articulated` finishes a round, so `unchanged` also gives `not_finished` (`validate.py:138`, `validate.py:685-687`).
- README note 5, line 606: "Only no_candidate, not_finished and validation_error count". In LiDAR sculpt mode, `lidar_target`, `lidar_regression` and `lidar_error` also count (`validate.py:594-600`, `validate.py:51-55`).
- README note 5, line 843-844: Claude exit codes 0, 2, 3 and 130. The code also exits with 1 (end reason `error`) on any other exception (`claude_agent.py:43`, `claude_agent.py:986-988`).
- README note 5, line 780: `docker run --rm --init --gpus all --user UID:GID`. The code also passes `--entrypoint=` and `--label harpor.sandbox=1` (`controller.py:108`).
- README note 5, line 462: the helpers are `export_glb`, `review`, `checkpoint` and `finish`. The tool server accepts nine commands (`server.py:27-28`).
- README note 5, line 435-436: the controller runs the agent "once per object in its own Apptainer container". A web app session runs one agent per round, the Claude loop runs on the host, and the sandbox can be docker (`controller.py:1109-1151`, `controller.py:226-233`, `controller.py:177-205`).
- README note 5, line 520: "export time moves the deadline by at most 600 s". The 600 s cap covers export and `simulate` time together (`tools.py:90-92`, `controller.py:389-411`).
- README note 5, line 829-830: effort "xhigh from the controller and the web app". The web app runs Fable at `high`, and the job's effort replaces either default (`agent_step.py:69`, `agent_step.py:243`). The Fable paragraph of the README (line 858) agrees with the code.
- `controller.run_session` docstring (line 1188-1190 and 1194-1195): `surface` is added for a refinement, and with rounds it is "that check's". The code always sets `surface` to `surface.compare` of the deliverable against `S/original.glb`, in both modes (`controller.py:1246`).
- `codex/AGENTS.md` line 3: `/work` is "the only folder you can write to". The Codex container mounts `/session` read-write too (`controller.py:147-150`, `controller.py:208-213`).

## Open questions

- In a docker sandbox, `PREPEND_PATH=/opt/harpor-agent/bin` arrives as an ordinary variable (`controller.py:202-205`). Docker does not interpret it, and the Dockerfile's `PATH` does not list `/opt/harpor-agent/bin`. I could not find what puts the helper client on `PATH` in a docker sibling. Only a fake docker command tests the docker sandbox, so no test shows that the helpers run by name there.
- Under Apptainer, the helper Blender container gets no `--net --network none` (`controller.py:243`, `network=docker_image(sif) is None`). The code comment says only that docker Blender containers have no network. Whether an Apptainer Blender container reaches the network is not stated.
- When a key file lacks `OPENAI_API_KEY`, the key wrapper sets an empty `CODEX_API_KEY`. What the Codex CLI then does is outside the code.
- The README's teddy run and the measured times in `SYSTEM.md` come from earlier sessions that I cannot verify from the code.
