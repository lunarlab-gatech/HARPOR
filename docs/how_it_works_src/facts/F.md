# Facts of agent F: the agent's helper commands and Blender scripts

S is the agent session folder (the controller's `root`). `S/work` is mounted as `/work` in the agent's container. `S/control` is host only. NNN is a three-digit number from the events (`_count` of the event plus 1, over the whole session). Paths are relative to S or to the job folder J.

## Files

| Path | Written by | Read by | Content |
|---|---|---|---|
| `S/control/events.jsonl` | `tools.log_event` (every helper), controller (`round_start`) | `tools.read_events`, `round_events`, controller (`deadline`, `select_deliverable`, result counts) | one JSON object per line: `time` (Unix s), `event`, and the event's fields (table in the chapter) |
| `S/control/budget.json` | `tools.start_budget` | `tools._extend_budget`, `tools.time_left`, `_command` (export output) | `{started_at, budget_s}`, the clock record |
| `S/control/manifest.json` | `controller.prepare_session` | `tools.manifest` (mode, views) | copy of `input/manifest.json`; `mode` refinement or articulation |
| `S/control/parts.json` | `controller.prepare_session` | `tools.reserves` (through `validate.requirements`) | host copy of the parts record; requirements with `status`, `reserve`, `parent`, `id` |
| `S/control/staging/NNN.glb`, `NNN.json` | `blender/export_glb.py` | `tools.export_glb` (read once, then moved) | the export and its report before the host moves them; removed before each export |
| `S/control/exports/NNN.glb`, `NNN.json` | `tools.export_glb` (`os.replace` from staging) | `review`, `review_articulation`, `simulate`, export cache, `lidar_geometry` | host's copy of each export; read-only for the helpers' Blender, invisible to the agent |
| `S/control/tmp*.glb` | `tools.host_file` (`NamedTemporaryFile`) | `controller.check_size` (in `finish`), `tools.link_meshes` (in `review_articulation`) | temporary copy of the hashed bytes; deleted after use |
| `S/control/candidate.log` | `controller.build_candidate` | people | Blender log of `make_candidate.py` |
| `S/control/previews.log` | `controller.make_previews` | people | Blender log of the previews and LiDAR baseline errors |
| `S/work/run_budget.json` | `tools.write_budget` (temp file and `os.replace`) | the agent only | `budget_s`, `started_at`, `started_at_iso`, `deadline`, `deadline_iso`, `excluded_s`, `exports`, `export_timeout_s`, `simulations`, `simulate_timeout_s`, `max_excluded_s`, and `round`, `kind` with rounds |
| `S/work/candidate.blend` | `make_candidate.py`, then the agent, `set_joint.py`, `add_part.py`, `move_faces.py` | `export_glb.py`, the helpers | the agent's Blender scene, images packed |
| `S/work/exports/NNN.glb`, `NNN.json` | `tools.give` (through `put`) | agent, `checkpoint`, `finish`, controller | agent's copy of the export and its report |
| `S/work/exports/NNN.log` | `tools.export_glb` | agent | Blender log of export NNN |
| `S/work/reviews/<receipt>/args.json` | `tools.review` | `blender/review.py` | `root`, `out`, `clay`, `views`, `candidate` (host copy path), `original` (`work/original/original.glb`), `detail`, `tint` |
| `S/work/reviews/<receipt>/blender.log` | `tools.review` | agent | Blender log of the render |
| `S/work/reviews/<receipt>/<view>_<asset>.png` | `review.py` | agent | one render per view (`viewNN`, `orbitN`, `detailN`) and asset (`original`, `candidate`) |
| `S/work/reviews/<receipt>/sheet.png` | `review.py` | agent | the review sheet, at most 2048 px and 2,560,000 pixels |
| `S/work/reviews/<receipt>/review.json` | `review.py` | `tools._command` (output), `tools._review_lidar`, agent | `clay`, `tint`, `views` (name, PNG names, `crop`, `scale`, `iou_<asset>`), `bbox`, `center_shift`, `extent_ratio` |
| `S/work/reviews/<receipt>/receipt.json` | `tools.review` | agent only (the host never reads it) | `receipt`, `glb`, `sha256`, `clay`, `cached`, `tint`, `sheet`, `review`, `time`, `lidar` |
| `S/work/reviews/<receipt>/lidar.json`, `lidar_viewNN.png` | `lidar_geometry.review_outputs` through `tools.review` | `lidar_sculpt`, agent | LiDAR fits of the review (chapter 9); only with LiDAR evidence |
| `S/work/checkpoints/NNN-<receipt>.glb` | `tools.checkpoint` | `controller.select_deliverable` | read-only copy (mode 0444) of a reviewed GLB |
| `S/work/checkpoints/NNN-<receipt>.json` | `tools.checkpoint` | agent | `receipt`, `glb`, `sha256`, `status` (`needs_review`), `defect`, `time` |
| `S/work/finish.json` | `tools.finish` | agent (the controller reads the `finish` event) | `receipt`, `verdict`, `reason`, `limitations`, `glb`, `sha256`, `time` |
| `S/work/set_joint/NNN.json` | `blender/set_joint.py` (created exclusively) | `tools.set_joint` | `ok`, `error`, `child`, `previous`, `warnings`, `joints`, `links`, `holders`, `seconds` |
| `S/work/set_joint/NNN.log` | `tools.set_joint` | agent | Blender log |
| `S/work/set_joint/NNN_undo.json`, `NNN_undo.log` | `set_joint.py`, `tools.set_joint` | `tools.set_joint` | the undo run of a refused change |
| `S/work/joints.json` | `tools.set_joint` | agent | `joints`, `links`, `holders`, `problems`, and `root`, `fixed_base`, `loose` for a valid tree |
| `S/work/add_part/NNN.json` | `blender/add_part.py` | `tools.add_part` | `ok`, `error`, `name`, `source`, `warnings`, `part`, `rest`, `pieces`, `area`, `share_of_source`, `share_of_object`, `box`, `links`, `seconds` |
| `S/work/add_part/NNN.log`, `NNN_before.blend` | `tools._cut_run` | agent | Blender log, and the scene before the cut (undo by copying it over `candidate.blend`) |
| `S/work/move_faces/NNN.json` | `blender/move_faces.py` | `tools.move_faces` | `ok`, `error`, `source`, `target`, `warnings`, `moved`, `area`, `share_of_source`, `after`, `links`, `seconds` |
| `S/work/move_faces/NNN.log`, `NNN_before.blend` | `tools._cut_run` | agent | Blender log and the scene before the move |
| `S/work/reviews_articulation/<receipt>/report.json` | `tools.review_articulation` | agent | `receipt`, `glb`, `sha256`, `states`, `tolerance`, `diagonal`, `samples_per_link`, `links`, `joints`, `seconds`; or `error` with empty `links` and `joints` |
| `S/work/reviews_articulation/<receipt>/args.json` | `tools.review_articulation` | `blender/review_articulation.py` | `root`, `out`, `clay`, `views`, `candidate`, `links`, `orbit`, `states` (name, t, 4x4 motions per link) |
| `S/work/reviews_articulation/<receipt>/render.json` | `review_articulation.py` | agent | `clay`, `states`, `views` (crop, scale, one PNG per state), `center`, `diagonal` |
| `S/work/reviews_articulation/<receipt>/receipt.json` | `tools.review_articulation` | agent only | `receipt`, `glb`, `sha256`, `clay`, `cached`, `joints`, `states`, `sheet`, `report`, `time` |
| `S/work/reviews_articulation/<receipt>/sheet.png`, `<view>_sK.png`, `blender.log` | `review_articulation.py`, tools | agent | renders of each state and the sheet |
| `S/work/simulate/sNNN-<sha12>/report.json` | `tools.simulate` (`fileio.write_json`) | agent | copy of the `validate.check` report |
| `S/work/original/previews/` (`viewNN_original.png`, `orbitN_original.png`, `sheet.png`, `review.json`) | `review.py` through `controller.make_previews` | agent | previews of the original before the clock starts |
| `S/work/original/previews/args.json` | `controller.make_previews` | `review.py` | deleted after the previews |
| `J/run/parts.glb` | `blender/split_parts.py` | parts stage, agent session (`original.glb` of an articulation) | one mesh object per found part, cuts capped |
| `J/run/parts/split_report.json` | `split_parts.py` | `harpor.parts.stage` | `faces_in`, `faces_npz`, `mapping`, `unmatched`, `welded_vertices`, `custom_normals_cleared`, `parts`, `names_again`, `warnings`, `seconds` |
| `J/run/parts/split.log` | `harpor.parts.stage.split` | people | Blender log of the split |
| `J/turntable/args.json`, `J/turntable/blender.log` | `harpor/webapp/turntable.py` | `blender/turntable.py`, people | arguments and log of the 360 video render |
| `J/turntable/frames/NNNN.png` | `blender/turntable.py` | `harpor/webapp/turntable.py` (encode) | 8-bit RGB frames 0001.png onward; deleted after encoding |

## Environment variables

| Name | Default | Read by | Meaning |
|---|---|---|---|
| `HARPOR_TOOL_SOCKET` | `/opt/harpor-agent/sock/tools.sock` | `harpor/agent/bin/harpor_tool.py` | Unix socket of the tool server; the controller sets it in the agent's containers (`HELPER_ENV`) |
| `PREPEND_PATH` | `/opt/harpor-agent/bin` (set by `controller.HELPER_ENV`) | Apptainer | puts the helper commands first on `PATH` in the container |
| `HARPOR_WORK` | `/work` | `tools.main` | the work folder on the host, resolved; the tool server sets `S/work` |
| `HARPOR_CONTROL` | the folder `control` next to `HARPOR_WORK` | `tools.main` | the control folder, resolved; the tool server sets `S/control` |
| `HARPOR_BLENDER` | `blender` | `tools.main` | Blender command prefix, split like a shell line; the tool server sets the `blender_command` container |
| `HARPOR_MUJOCO` | unset | `harpor.agent.validate` (through `simulate`) | Python of envs/mujoco, split like a shell; unset gives `sim_unavailable` |
| `PYTHONPATH` | the repository (set by the tool server) | the helper process | lets `python -m harpor.agent.tools` import the repository |
| `PYTHONSAFEPATH` | `1` (set by the tool server) | the helper process | keeps the starting folder off `sys.path` |

## Private files and folders

| Path | Mode | Content |
|---|---|---|
| `S/control/` | never mounted in an agent container | events, clock record, manifest and parts copies, host copies of exports, staging |
| `S/control/staging/` | read-write only for the helpers' Blender container | staged exports and reports |
| `S/control/exports/` | read-only for the helpers' Blender container, invisible to the agent | host copies of exports |
| socket folder `harpor-*` (`tempfile.mkdtemp`) | 0700 on the host, bound read-only at `/opt/harpor-agent/sock` | `tools.sock` |
| `S/work/checkpoints/NNN-<receipt>.glb` | 0444 | checkpoint copy |

## Constants

| Name | Value | File | Meaning |
|---|---|---|---|
| `EXPORT_TIMEOUT_S` | 180.0 s | `harpor/agent/tools.py` | cap of one export run and of its off-clock seconds |
| `SIMULATE_TIMEOUT_S` | 270.0 s | `tools.py` | cap of `simulate` with its export, and of its off-clock seconds; stays under Claude's 300 s command limit |
| `SIMULATE_MIN_S` | 30.0 s | `tools.py` | least time for the host check of `simulate` after its export |
| `OFF_CLOCK` | export 180, simulate 270 | `tools.py` | helper kinds whose `_started` and `_done` events move the deadline |
| `MAX_EXCLUDED_S` | 600.0 s | `tools.py` | cap on export plus simulate time per round |
| `REVIEW_TIMEOUT_S` | 300.0 s | `tools.py` | render of `review` and `review_articulation` |
| `SET_JOINT_TIMEOUT_S` | 120.0 s | `tools.py` | one Blender run of `set_joint` |
| `ADD_PART_TIMEOUT_S` | 180.0 s | `tools.py` | one Blender run of `add_part` or `move_faces` |
| `MAX_PLANES` | 6 | `tools.py` | planes of one selection (a box) |
| `MAX_FACES_BYTES` | 64 MiB (64 << 20) | `tools.py` | size cap of a `--faces` file |
| `MAX_TINTS` | 4 | `tools.py` | links that one review tints |
| `VERDICTS` refinement | complete, unchanged, needs_review | `tools.py` | verdicts of `finish` in a refinement |
| `VERDICTS` articulation | articulated, unchanged, needs_review | `tools.py` | verdicts of `finish` in an articulation |
| `MAX_LIMITATIONS` | 3 | `tools.py` | limitations of `finish` |
| `MAX_DETAIL_VIEWS` | 4 | `tools.py` | detail cameras of `review` |
| `MAX_READ_BYTES` | 2 GiB (2 << 30) | `tools.py` | default size cap of `read_file` |
| `RECEIPT` | `[ra]\d{3}-[0-9a-f]{12}` | `tools.py` | receipt pattern; r for review, a for review_articulation |
| `AXIS_TOLERANCE` | 1e-3 | `tools.py` | a set_joint axis this close to unit length is normalized |
| `MAX_JOINT_ROWS` | 15 | `tools.py` | joint rows in set_joint's output |
| `MAX_REVIEW_ROWS` | 11 | `tools.py` | joint rows in review_articulation's output |
| `MAX_SIMULATE_ROWS`, `MAX_SIMULATE_FINDINGS` | 8, 6 | `tools.py` | requirement and finding rows in simulate's output |
| `STATES`, `MIN_STATES`, `MAX_STATES` | 3, 2, 5 | `tools.py` | `review_articulation --states` default and range |
| `ORBIT_AZIMUTHS` | (-45.0, 45.0) degrees | `tools.py` | the two orbit views of review_articulation, 25 degrees up |
| `SAMPLES` | 2000 | `tools.py` | surface samples per moving link |
| `DEPTH_TOLERANCE` | 0.005 of the object's diagonal | `tools.py` | depth below which a sample inside another link does not count (cut faces touch at rest) |
| `THIN_TOLERANCE` | 0.25 of a link's thinnest OBB extent | `tools.py` | caps a link's tolerance, so a part passing through a thin part is found |
| `MAX_HOLE` | 0.2 of the link's box diagonal | `tools.py` | largest rim box diagonal of a hole that gets a lid (owner, 2026-11-26) |
| `RAY` | (1.0, 0.0123, 0.0071) | `tools.py` | ray direction of the inside test, near +x (about 50 times faster) |
| export report read cap | 1 MiB (1 << 20) | `tools.py` | staged and cached `NNN.json` |
| record read cap | 4 MiB (1 << 22) | `tools.py` | records of set_joint, add_part, move_faces |
| review.json read cap | 16 MiB (1 << 24) | `tools.py` | review output and LiDAR part |
| `COMMANDS` | the nine helper names | `harpor/agent/server.py` | commands that the tool server accepts |
| `MAX_ARGS`, `MAX_ARG_CHARS`, `MAX_OUTPUT_CHARS` | 64, 4096, 16384 | `server.py` | request and reply limits |
| request line limit | 524,288 bytes (2 x 64 x 4096) | `server.py` | `readline` cap of one request |
| `TERM_GRACE_S` | 3.0 s | `server.py` | wait after SIGTERM before SIGKILL of a helper's group |
| `SOCKET` | `/opt/harpor-agent/sock/tools.sock` | `harpor/agent/bin/harpor_tool.py` | default socket path |
| client receive chunk | 65,536 bytes | `harpor_tool.py` | `recv` size |
| `CV_TO_BLENDER_CAMERA` | diag(1, -1, -1, 1) | `harpor/agent/blender/render_common.py` | OpenCV camera axes to Blender camera axes |
| `SHEET_MAX_SIDE` | 2048 px | `render_common.py` | longest side of a sheet |
| `SHEET_MAX_PIXELS` | 2,560,000 (2500 x 32 x 32) | `render_common.py` | pixel cap of a sheet |
| `PANEL` | 512 px | `render_common.py` | width of a sheet panel, side of orbit and detail views |
| `INPUT_LONG` | 768 px | `render_common.py` | long side of a cropped input view |
| Cycles samples, seed | 32, 0 (denoising on) | `render_common.py` | render settings of reviews |
| world color | gray 0.5 | `render_common.py` | ambient light of reviews |
| sun | energy 3.0, light along (0.3, 1.0, 0.6) in W | `render_common.py`, `turntable.py` | key light |
| clay material | base color 0.6 gray, alpha 1 | `render_common.py` | `--clay` override |
| orbit views | 6, FOV 40 deg, 25 deg up, distance 0.55 D / sin 20 deg | `render_common.py` | orbit cameras (D = box diagonal) |
| detail views | FOV 30 deg, distance 1.1 R / sin 15 deg | `render_common.py` | close-up cameras |
| clip range | 1e-3 D to 1e3 D | `review.py`, `review_articulation.py` | camera clip planes |
| crop margin, min size | 0.08 of the long side, 32 px | `harpor/agent/blender/crop.py` | crop window defaults |
| projection depth floor | 1e-9 | `crop.py` | points nearer than this are behind the camera |
| `TINTS` | orange, blue, green, magenta | `review.py` | (1.0, 0.3, 0.0), (0.0, 0.45, 1.0), (0.1, 0.75, 0.2), (0.9, 0.1, 0.7) |
| mask and silhouette threshold | 0.5 | `render_common.py`, `review.py` | mask red channel and render alpha |
| overlay weight | 0.5 of the render's alpha | `review.py` | overlay of the main render on the photo |
| `KEY` | `harpor_joint` | `export_glb.py`, `set_joint.py` | custom property and glTF extras key of a joint |
| box warning | 1% of the box diagonal | `export_glb.py` | re-import box shift that gives a warning |
| face mapping tolerance | 1e-4 D (centroid box diagonal) | `split_parts.py` | polygon to faces.npz match |
| weld distance | 1e-6 of the box diagonal | `split_parts.py`, `part_cut.py`, `move_faces.py` | `remove_doubles` distance |
| `TAG`, `SEAM` | `harpor_new`, `harpor_seam` | `part_cut.py` | face tag layer and cut edge layer |
| `CAP`, `CANDIDATE`, `NEW`, `REST` | 3, 2, 1, 0 | `part_cut.py` | face tag values |
| plane tolerance | 1e-6 of the W box diagonal | `part_cut.py` | inside test of planes |
| cap UV tolerance | 1e-9 | `part_cut.py` | `is_cap`: every corner has one UV |
| least normal length | 1e-12 | `part_select.py` | `unit_planes` refuses shorter normals |
| transform agreement | atol 1e-9 | `move_faces.py` | source and target world matrices |
| turntable defaults | frames 180, fps 30, panel 640, samples 32, elevation 0 | `turntable.py` | ARGS.json defaults |
| turntable camera | FOV 30 deg, distance 1.3 r / tan 15 deg, background gray 0.82 | `turntable.py` | r = half the box diagonal |
| `SPLIT_TIMEOUT_S` | 600 s | `harpor/parts/stage.py` | split_parts.py run |
| previews and candidate timeouts | 300 s each | `harpor/agent/controller.py` | `make_previews`, `build_candidate` |
| `finish_wait_s` | 3.0 s | `controller.py` (`run_agent`) | SIGINT this long after the finish event |
| `SIZE_RATIO` | (0.5, 2.0) | `controller.py` | size check that `finish` applies |
| web app turntable | 240 frames, 30 fps, 720 px, 32 samples, 20 deg, 1200 s | `harpor/webapp/turntable.py` | values passed to turntable.py |
| `COMMAND_TIMEOUT_S` | 300 s | `harpor/agent/claude_agent.py` | Claude shell command limit that `SIMULATE_TIMEOUT_S` stays under |

## Commands

| Command | Runs in | What it does |
|---|---|---|
| `export_glb [--blend PATH]` | agent container, executed on the host | exports the saved scene to `exports/NNN.glb` off the clock, with a cache |
| `review [--clay] [--tint LINK ...] [--detail X Y Z R DX DY DZ ...]` | agent container, executed on the host | exports, renders original and candidate, writes the receipt `rNNN-<sha12>` |
| `checkpoint --receipt ID --defect TEXT` | agent container, executed on the host | read-only copy of a reviewed GLB, labeled needs_review |
| `finish --receipt ID --verdict V --reason TEXT [--limitation TEXT ...]` | agent container, executed on the host | hands off the reviewed GLB; ends the round |
| `set_joint --child C --parent P --type T [--origin --axis --lower --upper]` or `--remove` | agent container, executed on the host | sets or removes a joint in candidate.blend, undoes a change that adds a problem |
| `add_part --name RESERVE [--source OBJ] (--faces FILE or --plane ... --seed X Y Z)` | agent container, executed on the host | cuts a reserved part out of a part object |
| `move_faces --from HOLDER --to OWNER (--faces FILE or --plane ... --seed X Y Z)` | agent container, executed on the host | moves faces between two part objects |
| `review_articulation [--states K] [--clay]` | agent container, executed on the host | exports, poses the joints, tests penetration, renders, receipt `aNNN-<sha12>` |
| `simulate` | agent container, executed on the host | exports and runs the host check off the clock |
| `python3 /opt/harpor-agent/bin/harpor_tool.py CMD ARGS` | agent container | client: one JSON line over `HARPOR_TOOL_SOCKET` |
| `<python> -m harpor.agent.tools CMD ARGS` | host (tool server, cwd repo) | runs one helper |
| `blender -b --factory-startup [--disable-autoexec F.blend] --python-exit-code 1 --python SCRIPT.py -- ARGS` | helpers' Blender container | the Blender command of every helper (`blender_argv`) |
| `blender ... --python make_candidate.py -- original.glb candidate.blend` | helpers' Blender container | builds candidate.blend before the clock |
| `blender ... --python split_parts.py -- posed.glb faces.npz parts.glb split_report.json` | Blender in the agent SIF (parts stage) | splits the posed mesh into capped parts |
| `blender ... --python turntable.py -- args.json` | Blender in the agent SIF (web app) | renders the 360 video frames |
| `lidar_sculpt --receipt R --patch L1 --op plane or push [--strength S]` | agent container, its own Blender | one bounded LiDAR sculpt pass (chapter 9) |

## Terms

| Term | Meaning |
|---|---|
| helper | one of the nine commands that the agent calls by name and that run on the host |
| tool server | `ToolServer`, the host process that runs helpers over a Unix socket, one request at a time |
| control folder | `S/control`, host only: events, clock record, host copies |
| host's copy | `control/exports/NNN.glb`, the bytes that Blender wrote; reviews and simulate read it |
| agent's copy | `work/exports/NNN.glb`; checkpoint, finish and the controller test it against the logged hash |
| receipt | `rNNN-` or `aNNN-` plus 12 hex digits of the GLB hash; names a review folder and keys its event |
| off the clock | time that moves the deadline: exports and simulate's host check, capped per run and at 600 s per round |
| export cache | reuse of the newest export when the .blend hash and both copies are unchanged |
| detail rig | the close-up cameras of `review --detail` |
| clay | the gray override material of `--clay` |
| tint | one plain material color for a link in a review |
| link | a visible mesh object of the scene, a mesh node of the GLB |
| loose link | a link without a joint that is not the root; welded to its holder or the root |
| holder | the nearest ancestor glTF node of a link that holds a mesh |
| carrier | the link whose motion a link shares (itself for the root and moving children) |
| state | one pose of review_articulation, s0 to sK-1, every joint at lower + t (upper - lower) |
| reserve | the name of a link that add_part can create for a part the split did not find |
| cut edge | an edge between faces of different parts or tags, marked in `harpor_seam` |
| cap face | a face that closes a cut hole: material 0, flat, one UV for all corners |
| planning round | a round of kind replan, in which every helper refuses to run |
| staging | `control/staging`, where Blender writes each export before the host moves it |

## README and code differences

- README.md:519-521 says that export time moves the deadline by at most 600 s and that only the newest unfinished export can pause the clock. The code caps export and simulate time together at 600 s per round (tools.py:90-92). The newest unfinished export or simulate check pauses the clock (controller.py:389-412).
- README.md:462-467 lists four helpers and says that `events.jsonl` records every export, review, checkpoint and finish. The code has nine helpers (server.py:27-28), and the events also include `joint`, `part`, `faces_moved`, `review_articulation`, `simulate_started`, `simulate_done` and `round_start`.
- The docstring at harpor/agent/blender/split_parts.py:7-8 points to "README.md note 10, step 4" for the split steps (parts, weld, cut and cap, export and check). README note 10 (README.md:2136-2282) has no numbered step 4 and does not describe these steps.
- README.md:848-849 gives the budget B in the time-left line as 900 s for a build and 450 s for a repair. The articulation build of the web app has 1,500 s (agent_step.py:74), and a planning round has 300 s (controller.py:81). In a planning round every helper refuses to run (tools.py:1452-1454). The README is incomplete here rather than wrong.

## Open questions

- The function `_requirement_row` (tools.py:1220) prints `reduced: P% of its span target of T rad` for any requirement row. Whether `validate` can mark a prismatic requirement as reduced, which would make the unit wrong, belongs to validate.py (agent G).
- The file render_common.py:19 sets `SHEET_MAX_PIXELS = 2500 * 32 * 32`. The code gives no reason for this value.
- A Claude shell command stops after 300 s (claude_agent.py:83). A `review` can take up to 180 s of export plus 300 s of render. The tool server then finishes the helper and drops the reply (server.py:60-61). What the agent sees in that case comes from claude_agent.py and was not traced here.
- The function `mesh_box` (export_glb.py:36) raises on a scene without visible meshes (`np.concatenate` of an empty list). The export then fails with a Blender traceback in `exports/NNN.log` and no specific message. No caller turns this into a clearer message.
- The scripts add_part.py and move_faces.py compute areas from the mesh's own coordinates (Blender polygon areas). The printed "m2" equals square meters in W only for objects with identity transforms, which split parts have. Whether any part object can carry a scale was not verified.
