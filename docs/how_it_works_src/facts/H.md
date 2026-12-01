# Facts of agent H: Articulated objects

## Files

| Path | Written by | Read by | Content |
|---|---|---|---|
| J/job.json (keys `articulated`, `parts`) | `jobs.create_job`, `Runner.submit_build` through `jobs.parts_settings`, `Runner.resume` on a confirmation, `Runner._run_stage` (sets `parts.confirmed` false before `propose`) | `steps.articulated`, `steps.parts_mode`, `steps.split`, `propose.run`, `propose_user` | `articulated` (default false); `parts` = {`mode` vlm, vlm_edit or user; `list`; `confirmed`; `split` false only when the split is skipped} |
| J/run/input/images/<view>.png | Stage A (input) | `propose.run` (view 0, first in natural order), `part_masks` | the selected photos |
| J/run/posed.glb | Stage A `place` (input) | `vote.run`, `vote.whole`, `split_parts.py`, `stage.finish` | the posed mesh; trimesh face order with force="mesh" is the face order of faces.npz |
| J/run/cameras.json | Stage A `place` (input) | `vote.cameras` | per view: name, K, w2c, width, height, mask |
| J/run/masks/<view>.png | Stage A (input) | `vote.view_maps` | object mask of each view; the rendered silhouette replaces a missing file |
| J/run/proposal.json | `propose.run`, `propose.confirm` | `part_masks` (CLI `--proposal`), `vote.run`, `vote.whole`, `stage.finish`, `steps.pause_after`, server GET /parts, `run.part_review`, `jobs package` | part list: source, agent, model, effort (VLM), noun, base, parts [{name, parent, joint, count, axis_hint}], requirements [{part, joint, text, range, source}], warnings, seconds, attempts (VLM), answer (VLM, at most 4,000 chars), mode, confirmed and edited (after a confirmation) |
| J/run/parts/sam3/<slug>/<view>_<k>.png | `harpor.stage_a.part_masks` | `vote.instances` | instance k (by score, from 0) of a part in a view; mode L, 0 or 255, photo size |
| J/run/parts/sam3/part_masks.json | `part_masks` | `vote.instances` | model, revision, transformers, torch, device, load_seconds, threshold 0.4, mask_threshold 0.5, seconds, peak_gib, views, size_wh, parts [{name, slug, instances, views {view: [{index, score, box_xyxy, mask_px, file}]}}], not_found |
| J/run/parts/sam3/check/<view>.jpg | `part_masks` | server GET /parts (`checks`), file route | photo with every instance tinted (0.35), outlined, labelled "<slug> <k>: <score>"; long side at most 1,600 px; JPEG quality 90 |
| J/run/parts/.tmp_sam3/ | `part_masks` | none (renamed to sam3 at the end) | temporary output folder; a rerun replaces sam3/ as a whole |
| J/run/parts/faces.npz | `vote.run` or `vote.whole` (written under .tmp_faces.npz, then renamed) | `split_parts.py`, `stage.finish` | part int32 (F,), names str (P,) base first, centroids float64 (F, 3) in W, score float32 (F,) |
| J/run/parts/vote.json | `vote.run` or `vote.whole` | `stage.finish`, stage printout | base, names, clusters, dropped_instances, views, counts {faces, instances, unseen, propagated, relabelled, absorbed}, settings, warnings, seconds |
| J/run/parts/split.log | `stage.split` (Blender output) | the user | log of the Blender split; named in every split error |
| J/run/parts/split_report.json | `split_parts.py` | `stage.split`, `stage.finish` | faces_in, faces_npz, mapping (order or nearest), unmatched, welded_vertices, custom_normals_cleared, parts [{name, faces, cap_faces, holes, open_seam_edges, fill}], names_again, warnings, seconds |
| J/run/parts.glb | `split_parts.py` | `stage.finish`, `agent_step` (original of the session), `steps.next_glb`, `physics_auto` align without an agent, `jobs package`, server file route | one mesh object per found part, root nodes without transforms, named by link name |
| J/run/parts.json | `stage.finish` (done marker of the `parts` stage, written last) | `agent_step` (copied into the session), `jobs package`, server file route | version 1, frame W, glb, glb_sha256, noun, base, source, agent, model, parts, requirements, seams, split, warnings |
| J/logs/propose.log, J/logs/parts.log | job runner | the user, `jobs.last_progress` (PROGRESS lines of part_masks) | stage logs; the job error quotes the last line |
| J/results.zip (parts.glb, parts.json, proposal.json) | `jobs package` | the user | an articulated job's split parts and part list |
| S/original.glb, S/work/original/original.glb | `controller.prepare_session` | controller, agent | copies of run/parts.glb (S = J/agent/s) |
| S/work/input/parts.json | `controller.prepare_session` | the agent | byte copy of run/parts.json |
| S/control/parts.json | `controller.prepare_session` | `harpor.agent.validate`, `tools.reserves` (add_part) | the host's copy of run/parts.json |
| S/work/input/manifest.json, S/control/manifest.json | `controller.prepare_session` | agent, controller | mode "articulation", parts "input/parts.json", source line ("split into parts by SAM 3 part masks" or "not split: one part object ...") |
| J/physics/links/<link>.glb | `harpor.physics.align --links-out` (align stage of an articulated job) | `harpor.physics.material_transfer` | one GLB per link (owned by agent I) |

## Environment variables

| Name | Default | Read by | Meaning |
|---|---|---|---|
| `HF_HOME` | `$G/.cache/huggingface` (set by `steps.command` for part_masks and in the Stage A lines) | transformers (SAM 3) | model cache folder |
| `HARPOR_SANDBOX` | unset, then `$G/sif/harpor-agent.sif` | `steps.config_from_env`, `steps.command` (`--sif` of split) | the sandbox: an Apptainer SIF or `docker:IMAGE` |
| `HARPOR_MUJOCO` | `$G/envs/mujoco/bin/python`, exported by `steps.command` for the agent stage of an articulated job | `agent_step.check_mujoco`, `harpor.agent.validate` | the Python of envs/mujoco for the host's joint check |
| `PYTHONUNBUFFERED` | 1 for every stage | Python | PROGRESS lines reach the log at once |
| `OMP_NUM_THREADS` | 16 unless the server sets it (Stage A lines) | numpy and friends | thread count of the vote, split and finish steps |

## Private files and folders

| Path | Mode | Content |
|---|---|---|
| /dev/shm/harpor-webapp-<uid>/<job_id>.env | folder 0700, file 0600 | OPENAI_API_KEY=... (astra) or ANTHROPIC_API_KEY=... (opus, fable) for the `propose` stage when the VLM lists the parts; deleted when the stage ends |

## Constants

| Name | Value | File | Meaning |
|---|---|---|---|
| `MAX_PARTS` | 12 | harpor/parts/propose.py | parts in a list, base included; prompt says at most 11 |
| `MAX_COUNT` | 8 | harpor/parts/propose.py | largest count of identical parts |
| `MAX_NAME` | 40 characters | harpor/parts/propose.py | longest cleaned part name |
| `MAX_HINT` | 120 characters | harpor/parts/propose.py | cut of axis_hint and of a requirement text |
| `MAX_RANGE` | 720 | harpor/parts/propose.py | largest kept range (degrees, or cm for a slide); range must be above 0 |
| `JOINTS` | revolute, prismatic, fixed, unknown | harpor/parts/propose.py | joints of a part list |
| `TEXT` | revolute "turns about its hinge or axle", prismatic "slides along its track", unknown "moves relative to its parent" | harpor/parts/propose.py | default requirement texts |
| answer cut | 4,000 characters | harpor/parts/propose.py | stored `answer` of a VLM proposal |
| attempts | 2 | harpor/parts/propose.py | requests per proposal (one retry with the reason) |
| `vlm.EFFORT` | high | harpor/agent/vlm.py | default effort of one request |
| `vlm.MAX_TOKENS`, `vlm.CLAUDE_MAX_TOKENS` | 64,000 | harpor/agent/vlm.py | thinking (reasoning) and answer share |
| `vlm.STREAM_TRIES` | 2 | harpor/agent/vlm.py | tries of a Claude stream that breaks off after opening |
| `vlm.IMAGE_SIDE` | 1,024 px | harpor/agent/vlm.py | long side of the JPEG of view 0 (quality 90) |
| `vlm.TIMEOUT_S` | 300 s | harpor/agent/vlm.py | read timeout of Claude's stream; client max_retries 2 |
| `vlm.ASTRA_TIMEOUT_S` | 1,200 s | harpor/agent/vlm.py | wait of Astra's single request |
| part_masks threshold | 0.4 | harpor/stage_a/part_masks.py | lowest instance score (detection times presence), CLI `--threshold` |
| part_masks mask_threshold | 0.5 | harpor/stage_a/part_masks.py | pixel threshold of SAM 3 masks |
| overlay | max side 1,600 px, tint 0.35, font width/60 (at least 12 px), 12 colours, JPEG quality 90 | harpor/stage_a/part_masks.py | check images |
| `render.MAX_SIDE` | 768 px | harpor/parts/render.py | long side of each face-index map |
| render near | 1e-6 | harpor/parts/render.py | a face with a vertex at this depth or less is skipped |
| render size limit | 8 × long side | harpor/parts/render.py | a face whose projected box reaches this is skipped |
| `MIN_SHARED` | 0.1 | harpor/parts/vote.py | least shared area (of the smaller instance) to cluster two instances |
| `MIN_IOU` | 0.5 | harpor/parts/vote.py | least IoU to cluster two instances |
| `MAX_COVER` | 0.8 | harpor/parts/vote.py | an instance covering more of the object mask is the whole object, in a view without base mask |
| `INSIDE` | 0.5 | harpor/parts/vote.py | share for unions and duplicates in one view |
| `WHOLE` | 0.8 | harpor/parts/vote.py | a part instance holding this share of the base mask is the whole object |
| `SEES` | 0.25 | harpor/parts/vote.py | a view sees a cluster well with this share of the best view's pixels |
| `MIN_AREA` | 0.003 | harpor/parts/vote.py | smallest cluster and smallest part, share of the surface |
| `PIECE` | 0.1 | harpor/parts/vote.py | a second piece below this share of its part joins a neighbour |
| `GROW`, `MIN_GROW` | 0.1, 0.02 | harpor/parts/vote.py | reach growth: of the box extent, at least of the object diagonal |
| `DILATE` | 0.01 | harpor/parts/vote.py | growth of the object mask, share of the map's long side (at least 1 px) |
| `SMOOTH` | 0.004 | harpor/parts/vote.py | border cost per unit length, times the object diagonal |
| face in instance | half of its visible pixels | harpor/parts/vote.py | rule for held faces and base support |
| regions cycles | 5 | harpor/parts/vote.py | most alpha-expansion cycles; a move needs a gain above 1e-9 of the energy |
| min_cut scale | 2^30 / sum of capacities | harpor/parts/vote.py | integer capacities so flows stay below 2^31 (scipy int32) |
| `fit_lines` max_lines | 4 | harpor/parts/geometry.py | seam lines per seam |
| `fit_lines` tol | max(2% of the edges' diagonal, half the median edge length) | harpor/parts/geometry.py | line tolerance |
| `fit_lines` min_share | 0.05 | harpor/parts/geometry.py | least share of seam length for another line |
| `fit_lines` pairs, seed | 400 random pairs (all pairs with 30 edges or fewer), seed 0 | harpor/parts/geometry.py | candidate lines, deterministic |
| `SPLIT_TIMEOUT_S` | 600 s | harpor/parts/stage.py | longest Blender split |
| split mapping tolerance | 1e-4 × centroid diagonal | harpor/agent/blender/split_parts.py | order match or nearest-centroid match |
| split weld distance | 1e-6 × centroid diagonal | harpor/agent/blender/split_parts.py | remove_doubles before the cut |
| `KEY` | harpor_joint | harpor/parts/joints.py | extras key of a joint |
| `TYPES`, `STATIC`, `FRAMES`, `WORLD` | (revolute, prismatic, fixed), (fixed), (W, S), world | harpor/parts/joints.py | joint schema names |
| `FIXED_DEFAULTS` | origin [0,0,0], axis [1,0,0], lower 0, upper 0 | harpor/parts/joints.py | defaults of a fixed joint |
| `FULL_TURN_TOL` | 0.01 rad | harpor/parts/joints.py | a revolute range of at least 2 pi − 0.01 is a full turn (no limit in exports) |
| axis unit tolerance | 1e-6 | harpor/parts/joints.py | axis length must be 1 within this |
| axis_rotation threshold | 1e-9 | harpor/parts/joints.py | 1 + a_x below this gives a half turn about z |
| `PART_REASON` | 200 characters | harpor/webapp/server.py | longest reason for a bad part list; quoted values over 40 chars keep 37 + "..." |
| `PARTS_MODES` | vlm, vlm_edit, user | harpor/webapp/steps.py | who lists the parts |
| `PARTS_AFTER` | propose | harpor/webapp/steps.py | stage after which an unconfirmed vlm_edit list pauses the job |
| `ADDED` | propose, parts | harpor/webapp/steps.py | stages that old job.json files lack; read as pending |
| `jobs.PARTS` | {"mode": "vlm", "list": [], "confirmed": false} | harpor/webapp/jobs.py | parts settings of a new job |
| `ARTICULATED_BUDGET_S` | 1,500 s | harpor/webapp/agent_step.py | build round of an articulation (owner, 2026-11-25) |

## Commands

| Command | Runs in | What it does |
|---|---|---|
| `python -m harpor.parts.stage propose --job J [--key-file F] [--agent astra, opus, fable or none] [--effort E]` | envs/sam3d, repo root | writes run/proposal.json from the VLM (view 0) or the typed list |
| `python -m harpor.stage_a.part_masks --run J/run --proposal J/run/proposal.json --out J/run/parts/sam3 [--threshold 0.4]` | envs/sam3seg | SAM 3 masks of the base and every part in every selected photo |
| `python -m harpor.parts.stage vote --job J` | envs/sam3d | face vote: run/parts/faces.npz and vote.json |
| `python -m harpor.parts.stage whole --job J` | envs/sam3d | for split false: every face in the base, other parts not_found |
| `python -m harpor.parts.stage split --job J --sif SIF [--blender CMD]` | envs/sam3d, Blender in the agent's SIF | run/parts.glb and run/parts/split_report.json, at most 600 s |
| `python -m harpor.parts.stage finish --job J` | envs/sam3d | checks parts.glb and writes run/parts.json |
| `blender -b --factory-startup --python-exit-code 1 --python split_parts.py -- POSED.glb FACES.npz OUT.glb REPORT.json` | agent's SIF (container sees J/run and the Blender scripts) | splits, caps, exports and re-imports the parts |
| `python -m harpor.webapp.run INPUT --prompt NOUN --articulated [--agent A] [--parts F or --edit-parts] [--no-split]` | envs/web | an articulated job from the command line |
| `python -m harpor.webapp.run --resume ID [--parts F]` | envs/web | accepts the waiting VLM list, or replaces it with F |
| `GET /api/jobs/{id}/parts` | web app server | proposal, parts settings, waiting, photo (view 0 check image), checks (part mask check images) |
| `POST /api/jobs/{id}/parts` with {parts, api_key?} | web app server | confirms an edited list while the job waits (400 bad list, 409 not waiting) |
| `POST /api/jobs/{id}/continue` without from | web app server | confirms the VLM list unchanged while the job waits |

## Terms

| Term | Meaning |
|---|---|
| articulated job | a job with job.json articulated true; adds the propose and parts stages and the articulation session |
| part list, proposal | run/proposal.json: the base and the moving parts with parent, joint, count, hint, and requirements |
| parts mode | vlm, vlm_edit or user: who lists the parts |
| base | the part that does not move; root of the part tree; joint fixed, count 1 |
| prompt | a part's name in the proposal, which is also the SAM 3 text prompt |
| slug | lowercase name with each run of characters other than a-z, 0-9 replaced by "_" |
| link | one mesh node of a GLB; each found part is one link named by its slug |
| requirement | what a moving part must do: part, joint, text, range, source; expanded to records in parts.json |
| reserve | link name that the agent can create with add_part for a not_found requirement record |
| instance | one SAM 3 mask of one prompt in one view |
| base mask | union of the kept base instances of one view |
| held faces | faces with at least half of their visible pixels in a view inside an instance |
| cluster | instances of one prompt from different views that stand for one physical part |
| support | area of a cluster's held faces over the surface area |
| share | a face's pixels inside a label's masks over its visible pixels in the label's views |
| reach | faces a part can take where no view sees them: its grown oriented box |
| alpha-expansion | graph-cut method of vote.regions; one minimum cut per label move |
| piece | connected faces of one label through shared edges |
| face-index map | render of the face index at each pixel (render.face_ids), −1 for none |
| seam | edges where two parts meet; seam lines are the hinge-axis candidates |
| cap face | face that closes a cut hole: material 0, flat, one mean UV |
| joint spec | extras.harpor_joint on a child node: version, frame, parent, type, origin, axis, lower, upper |
| frame W | OpenCV camera frame of view 0 (x right, y down, z forward), Blender's world |
| frame S | gravity frame of harpor.physics.align, z up |
| full turn | revolute joint with a range of at least 2 pi − 0.01 rad: wheel or caster swivel, no limit in exports |
| loose link | link other than the root without a joint; exports weld it to its holder or to the root |
| fixed base | root joint with parent world and type fixed |

## README and code differences

- harpor/parts/vote.py:14 points to "README.md note 10, step 3 (Vote)" and harpor/agent/blender/split_parts.py:7-8 to "step 4". README note 10 (README.md:2136-2282) has no numbered steps, so both pointers lead nowhere. The vote rules exist only in the code.
- README.md:2155-2156 says that a part that no view finds gets a reserve. The code gives a reserve to every not_found requirement record: each missing copy (count minus found) of a moving part, also when its cluster was dropped_small or unconfirmed. A part with joint fixed never gets one, because it has no requirement (harpor/parts/stage.py:216-229, harpor/parts/propose.py:191-193).
- README.md:1050 (note 7) says that every model is one rigid body. For a GLB with joints, the MJCF, URDF and USD exports write one link per part (README.md:2193-2197, harpor/physics/mjcf.py:32-37, harpor/physics/urdf.py:6-12, harpor/physics/usd.py:29-38).
- README.md:2152 says SAM 3 part masks run for every part. The code also segments the base, first, when the list has another part (harpor/stage_a/part_masks.py:49-52), and the vote uses the base masks (harpor/parts/vote.py:139-157, 450-456).
- Docstring, not README: harpor/parts/propose.py:11 calls Astra "GPT-6-Astra". The request uses gpt-6.2-astra (harpor/agent/tools.py:64, harpor/agent/vlm.py:139).
- Docstring, not README: harpor/parts/stage.py:25-31 lists the part keys of parts.json without open_seam_edges. The code writes open_seam_edges (harpor/parts/stage.py:317).
- Docstring, not README: harpor/parts/stage.py:11-13 places part_masks under propose. In the web app the part masks are the first command of the parts stage (harpor/webapp/steps.py:265-276).
- Docstring, not README: harpor/parts/propose.py:5-6 lists the proposal keys without effort, attempts, answer, mode, confirmed and edited, which run/proposal.json holds (harpor/parts/propose.py:280-283, 332, 358-359).
- Test docstring: tests/test_webapp_jobs.py:1870-1871 says the articulation session gets 900 s. The same test asserts 1,500 s (harpor/webapp/agent_step.py:74).
- Test name: tests/test_parts_geometry.py:47 is named "three parts give three pairs" but asserts two pairs (the lid and the bottom ring do not touch).
- Printout: harpor/parts/stage.py:342-344 calls the first fitted seam line "the longest". The first line is the one with the best MSAC score (harpor/parts/geometry.py:117-154), not necessarily the longest.

## Open questions

- "Paper Eq. 2" (harpor/parts/stage.py:39, harpor/parts/propose.py:28) does not say which paper. The README uses "the paper" for GATOR's paper and also cites PhysAg3D (arXiv 2610.39924v1). The chapter says "the paper" without a name.
- `geometry.topology` calls trimesh's `merge_vertices()` with default arguments on a mesh without visuals. I assume a merge by position only, as the docstring says, but I did not verify trimesh's rounding of "coincident".
- The meaning of the SAM 3 instance score "detection times presence" comes from the CLI help of part_masks. I did not trace it into the transformers post-processing.
- The Blender version of the SIF: harpor/agent/blender/cutting.py says Blender 5.2. I did not verify the SIF.
- Whether the server's GET /parts `photo` (scene/sam3_<slug>/check/<anchor>.jpg) always shows the same frame as the photo that the VLM saw (run/input/images/<first view>.png). The code comment says that the anchor is run view 0. I did not trace the selection code.
