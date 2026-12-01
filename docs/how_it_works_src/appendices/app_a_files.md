# Files of a job

This appendix lists the files that a job reads and writes. J is the job folder. `J/agent/s` is the agent session folder, which the chapters also call S. The last column names the chapter that describes the file in detail. When two chapters list the same file, the appendix keeps the longer description.

## The job folder J

| Path | Written by | Read by | Content | Ch. |
|---|---|---|---|---|
| `J/.results.zip.tmp` | `jobs.package` | renamed to `results.zip` | the zip while it is written | 12 |
| `J/job.json` | `jobs.create_job`, `jobs.update`, `jobs.update_stage`, the Runner, the calibration routes | every route, the Runner, `steps`, `run.py` | the whole job state (chapter table); never the API key; mode 0600, indent 1, atomic replace | 12 |
| `J/job.json "calibration"` | server `set_calibration`, `delete_calibration`, `Runner.submit_analyze` (deletes on a camera topic change) | `steps.done`, `lidar.calibration`, `jobs.lidar_settings`, `video.undistortion` | {name, bytes, sha256, lidar_topic} plus read_calibration's fields | 6 |
| `J/job.json "lidar"` | `jobs.create_job` (stray on), `Runner.submit_build` via `lidar_settings` | `steps.lidar`, `steps.skip`, `steps.done` | null, {"kind": "rosbag", "topic": T} or {"kind": "stray"} | 6 |
| `J/job.json (keys articulated, parts)` | `jobs.create_job`, `Runner.submit_build` through `jobs.parts_settings`, `Runner.resume` on a confirmation, `Runner._run_stage` (sets `parts.confirmed` false before `propose`) | `steps.articulated`, `steps.parts_mode`, `steps.split`, `propose.run`, `propose_user` | `articulated` (default false); `parts` = {`mode` vlm, vlm_edit or user; `list`; `confirmed`; `split` false only when the split is skipped} | 10 |
| `J/lidar/calibration/<name>` | calibration route (through `.tmp_<name>`) | `lidar` and `extract` stages | the uploaded calibration, one at a time; mode 0600 in a 0700 folder | 12 |
| `J/lidar/check/<view>.jpg` | `lidar_scale.check_image` (from `estimate`) | server (review page, ALLOW) | prep image dimmed, long side 640 px, mask outline, points colored by r over s | 6 |
| `J/lidar/cloud/<view>.glb` | `lidar.write_clouds` | `views.build_run` (copy), server only while lidar.json ok false | GLB nodes scan, used, diff (+ `_DIFF`, extras), da3 (bag only), glTF axes | 6 |
| `J/lidar/clouds.npz` | `lidar.cache_write` | `lidar.cache_read` | `<frame>_xyz` (camera points row for row with samples), `<frame>_scan`, float32 (M, 3), meters | 6 |
| `J/lidar/geometry/<view>.npz` | `lidar.write_geometry` | `views.copy_geometry` | xyz (float64, camera m), origin, pixel (prepared image), row (int64), flags (uint16) | 6 |
| `J/lidar/geometry/index.json` | `lidar.write_geometry` (after every NPZ) | `views.copy_geometry`, `agent_step.geometry_request` | version 1, kind, profile, sensor, capture, prep_sha256, crops, views | 6 |
| `J/lidar/samples.json` | `lidar.cache_write` (after the NPZ files) | `lidar.cache_read` | key, frames, clouds, info (source, extrinsic, intrinsics, time, frames, rays, warnings), points | 6 |
| `J/lidar/samples.npz` | `lidar.cache_write` | `lidar.cache_read` | one float32 (N, 3) array [u, v, z] per extracted frame, named f00012 | 6 |
| `J/video/<name>` | server upload (`PUT /api/upload`) | `video.py`, `rosbag.py`, `stray.py`, `lidar.py` | the uploaded video, bag or zip, mode 0600 | 4 and 5 |
| `J/video/<name>.part` | server upload | none | the upload while it streams, renamed at the end | 4 and 5 |
| `J/video/stray/.tmp/` | `stray.unpack` | none | the members while they stream, renamed to `export/` | 4 and 5 |
| `J/video/stray/.unpacked.json` | `stray.unpack` | `stray.unpack` | `{bytes, mtime_ns, root, members}`, the done marker of the unpack | 4 and 5 |
| `J/video/stray/export/` | `stray.unpack`, first in the `frames` stage | `stray.py`, `video.py`, `lidar.py` | the unpacked export: `rgb.mp4`, `odometry.csv`, `camera_matrix.csv`, `imu.csv`, `depth/NNNNNN.png`, `confidence/NNNNNN.png` | 4 and 5 |
| `J/logs/<stage>.log` | the Runner (header line), the stage process (stdout and stderr) | event stream `tick`, `jobs.progress`, `_last_line`, file route | every run of the stage, each from a line `== <stage> <YYYY-mm-dd HH:MM:SS>`; `PROGRESS x` lines | 12 |
| `J/logs/lidar.log` | job runner (stage stdout and stderr) | server SSE, `jobs._last_line` | PROGRESS lines, summary lines, warnings, the reason | 6 |
| `J/logs/propose.log, J/logs/parts.log` | job runner | the user, `jobs.last_progress` (PROGRESS lines of part_masks) | stage logs; the job error quotes the last line | 10 |
| `J/frames/.tmp_preview.mp4` | `video analyze` | none | the preview while it encodes | 4 and 5 |
| `J/frames/meta.json` | `video analyze` | server, `video extract`, `views select`, `lidar.py` | probe facts, per-frame `times`, `lv`, `rel`, `luma`, `clip_hi`, `clip_lo`, and `candidates`, `thumbs`, `thumb_size`, `preview` | 4 and 5 |
| `J/frames/pool.json` | `video extract` | `views select`, server, `steps.done` | `{pool, names, picks}` | 4 and 5 |
| `J/frames/preview.mp4` | `video analyze` (`Preview`) | server (`preview_of`), browser | H.264 preview, long side at most 640 px, mean rate at most 15 fps | 4 and 5 |
| `J/frames/stamps.json` | `video.analyze` (bag) | `lidar.camera_stamps` | topic, clock ("header" or "log"), header_ns, log_ns (index i = frame i) | 6 |
| `J/frames/thumbs/<i>.jpg` | `frames` stage | Jobs list (frame 0), frame grid | Thumbnails | 13 |
| `J/frames/thumbs/<idx>.jpg` | `video analyze` | browser page | a thumbnail, long side at most 320 px, JPEG quality 80 | 4 and 5 |
| `J/frames/topic_previews/<i>.jpg` | `video topics` | browser page | the middle message of topic i, long side 320 px, JPEG quality 85 | 4 and 5 |
| `J/frames/topics.json` | stage `topics` (`rosbag.image_topics`) | `lidar.rosbag_samples`, `jobs.lidar_settings`, server `set_calibration` | lidar, lidar_skipped, topics (frame_id, camera_axes, camera_axes_from, tf_links), tf | 6 |
| `J/frames/undistort.json` | `video.extract` (`video.undistortion`) | `lidar.undistorted`, `steps.done("extract")` | version 1, K (pinhole), size, source {K, D, model, size}, calibration_sha256, covered | 6 |
| `J/scene/images/f<idx:05d>.png` | `video extract` | `sam3_masks`, `mvsam3d prep`, `lidar.py` | the pool frames, full size, upright | 4 and 5 |
| `J/scene/sam3_<slug>/<name>.png` | `sam3_masks` | `mvsam3d prep` | the mask, L mode, 0 or 255, photo size | 4 and 5 |
| `J/scene/sam3_<slug>/check/<name>.jpg` | `sam3_masks` | browser review page | the photo with every instance outlined, picked ones in green | 4 and 5 |
| `J/scene/sam3_<slug>/sam3.json` | `sam3_masks` | `steps.done`, `steps.guard`, `views.measure`, server | instances, picks, warnings and model facts of every photo | 4 and 5 |
| `J/pool/da3_output.npz` | `mvsam3d da3` | `views.py`, `lidar.py`, `steps.done` | raw DA3 arrays of all pool views (see Terms) | 4 and 5 |
| `J/pool/input/images/<name>.png` | `mvsam3d prep` | `mvsam3d da3`, `views.py`, `lidar.py`, `steps.done` | the pool views at one size, RGB | 4 and 5 |
| `J/pool/input/object/<name>.png` | `mvsam3d prep` | `views.build_run` | a white RGBA image with the mask as alpha | 4 and 5 |
| `J/pool/lidar.json` | `lidar.scale` (stage `lidar`), last; `lidar.geometry` | `steps.done`, `steps.guard`, `views.metric_scale`, server (`lidar_compact`, `lidar_stale`, `scale_failed`), `agent_step.geometry_request`, `jobs.package` | the scale record: version, ok, s, reason, source, extrinsic, intrinsics, time, views, combine, da3, warnings, seconds, geometry | 6 |
| `J/pool/masks/<name>.png` | `mvsam3d prep` | `views.measure`, `views.build_run`, `lidar.py` | the mask at prep size, L mode | 4 and 5 |
| `J/pool/prep.json` | `mvsam3d prep` | `steps.done`, `lidar.py`, `lidar_scale.py` | `{scene, mask_prompt, max_side, aspect, views}` with the crop boxes | 4 and 5 |
| `J/selection.json` | `select` stage | Inputs tab views, review (through `GET /selection`), `facts_of`, `add` private test | Picks in run order, candidates, `ring`, `anchor`, `coverage_deg`, `min_spacing_deg`, `ok`, warnings | 13 |
| `J/turntable/.tmp_turntable.mp4` | `turntable.encode` | renamed to `turntable.mp4` | the MP4 before its frame count is verified | 12 |
| `J/turntable/args.json` | `turntable.render` | `harpor/agent/blender/turntable.py` | `assets` [{path, matrix}], `frames_dir`, `frames` 240, `fps` 30, `panel` 720, `samples` 32, `elevation` 20 | 12 |
| `J/turntable/args.json, J/turntable/blender.log` | `harpor/webapp/turntable.py` | `blender/turntable.py`, people | arguments and log of the 360 video render | 8 |
| `J/turntable/blender.log` | `turntable.run_blender` | the user | Blender's output, named in every render error | 12 |
| `J/turntable/frames/NNNN.png` | `blender/turntable.py` | `harpor/webapp/turntable.py` (encode) | 8-bit RGB frames 0001.png onward; deleted after encoding | 8 |
| `J/turntable/render.json` | `turntable.render` | `turntable.encode` | `glb`, `glb_rule`, `matrix`, `frames`, `side`, `fps`, `elevation_deg`, `render_s` | 12 |
| `J/turntable/turntable.json` | `turntable.encode`, last | `steps.done("turntable")` | render.json keys plus `codec`, `pix_fmt`, `width`, `height`, `frames`, `seconds`, `bytes`, `encode_s` | 12 |
| `J/turntable/turntable.mp4` | `turntable.encode` | file route, package, the page | H.264, yuv420p, 30 fps, 8 s, index first | 12 |
| `J/results.zip` | `jobs.package` | file route (download `<job_id>_results.zip`), `run.py` | the outputs (chapter table), without files that hold the key | 12 |
| `J/results.zip (lidar.json)` | `jobs.package` | user | copy of J/pool/lidar.json | 6 |
| `J/results.zip (parts.glb, parts.json, proposal.json)` | `jobs package` | the user | an articulated job's split parts and part list | 10 |

## The run folder J/run

| Path | Written by | Read by | Content | Ch. |
|---|---|---|---|---|
| `J/run/cameras.json` | `mvsam3d.cameras` (in `place`) | parts, agent, LiDAR code | per view `name`, `K` (3x3 at image size), `w2c` (4x4, relative to view 0), `width`, `height`, `image`, `mask` | 2 and 3 |
| `J/run/canonical.glb` | `mvsam3d.sam3d` | `vomp`, `place` | MV-SAM3D mesh, canonical z up turned to glTF y up by SAM 3D's `to_glb` | 2 and 3 |
| `J/run/da3_output.npz` | `views.build_run` | sam3d, place and later stages | picks' DA3 arrays, depth, pointmaps, pointmaps_sam3d and translations times s, metric_scale | 6 |
| `J/run/input/images/` | Stage A | `estimate_step.photo` | the input photos | 11 |
| `J/run/input/images/<i>.png` | `select` stage (`views.build_run`) | Inputs tab, "Views used" | The image of view i | 13 |
| `J/run/input/images/<view>.png` | Stage A (input) | `propose.run` (view 0, first in natural order), `part_masks` | the selected photos | 10 |
| `J/run/input/object/<i>.png` | `views.build_run` | MV-SAM3D loader | the mask of view i as alpha | 4 and 5 |
| `J/run/lidar/<i>.glb` | `select` stage (`views.build_run`) | LiDAR viewer | Points GLB with nodes `scan`, `used`, `da3`, `diff` | 13 |
| `J/run/lidar/geometry/<i>.npz` | `views.copy_geometry` | agent stage (`harpor.agent.lidar_geometry`) | copy of the pick's pool NPZ, unscaled | 6 |
| `J/run/lidar/geometry/index.json` | `views.copy_geometry` | `agent_step.geometry_request`, agent stage | version, kind, profile, pool_index_sha256, metric_scale, views (pool entry + index, pool_name, file, pool_file) | 6 |
| `J/run/masks/<i>.png` | `views.build_run` | `mvsam3d place`, agent | the mask of view i | 4 and 5 |
| `J/run/masks/<view 0>.png` | Stage A | `physics_auto.up_hint` | the mask of view 0 | 11 |
| `J/run/masks/<view>.png` | Stage A (input) | `vote.view_maps` | object mask of each view; the rendered silhouette replaces a missing file | 10 |
| `J/run/overlay_<i>.png` | `mvsam3d place` | server, browser | the silhouette in red over view i, with the mask outline in green | 4 and 5 |
| `J/run/overlay_<view>.png` | `mvsam3d.place` | the user | posed mesh over each view, for the first-run inspection of note 1 | 2 and 3 |
| `J/run/placement.json` | `mvsam3d place` | `steps.skip`, `steps.done`, `agent_step.py`, `material_transfer.py`, server | the fits, the checks, the poses and the units | 4 and 5 |
| `J/run/placement.json (frame keys)` | `mvsam3d.place` | agent step, UI | `frame_W`, `glb_axes`, `units`, `metric_scale`, `pose`, `pose_mvsam3d`, `posed_extent_W`, `posed_center_W` | 2 and 3 |
| `J/run/pose.json` | `mvsam3d.sam3d` | `place` | `rotation_wxyz`, `translation`, `scale`, `frame` ("canonical -> view 0 camera, PyTorch3D axes, row vectors (note 1), UNITS"), `views`, `view0`, `seed` | 2 and 3 |
| `J/run/posed.glb` | Stage A `place` (input) | `vote.run`, `vote.whole`, `split_parts.py`, `stage.finish` | the posed mesh; trimesh face order with force="mesh" is the face order of faces.npz | 10 |
| `J/run/posed.glb, J/run/parts.glb, J/refined.glb` | Stage A, `parts`, `agent` | Results viewers, Downloads | Meshes | 13 |
| `J/run/prep.json` | `views.build_run` | `agent_step.py`, `lidar.py` | `{source, metric_scale, views: [{name, pool_name, frame}]}` | 4 and 5 |
| `J/run/proposal.json` | `propose.run`, `propose.confirm` | `part_masks` (CLI `--proposal`), `vote.run`, `vote.whole`, `stage.finish`, `steps.pause_after`, server GET /parts, `run.part_review`, `jobs package` | part list: source, agent, model, effort (VLM), noun, base, parts [{name, parent, joint, count, axis_hint}], requirements [{part, joint, text, range, source}], warnings, seconds, attempts (VLM), answer (VLM, at most 4,000 chars), mode, confirmed and edited (after a confirmation) | 10 |
| `J/run/splat.ply` | `mvsam3d sam3d` | no HARPOR code | the Gaussians of the generation | 4 and 5 |
| `J/run/vomp/` | `vomp` stage, which removes it first | `align` stage, `physics_review.prepare` | the VoMP run folder; a retry from `vomp` removes it | 11 |
| `J/run/vomp/input.glb` | `vomp_run.py --opaque-input` | VoMP | opaque copy of `canonical.glb` (`align.make_opaque`), same binary chunk | 11 |
| `J/run/vomp/materials.npz` | VoMP `save_materials` | nothing in HARPOR | `voxel_data`: x, y, z, `youngs_modulus`, `poissons_ratio`, `density`, `segment_id` at the predicted voxels | 11 |
| `J/run/vomp/summary.json` | `vomp_run.run_glb` | `steps.done("vomp")`, `load_predictions`, `physics_review.prepare` | `glb`, `config`, voxel counts, `median`, `p05_p95`, `rigid_body` in canonical units, `seconds`, `gpu_peak_gb` | 11 |
| `J/run/vomp/voxels.npz` | `vomp_run.run_glb` | `material_transfer.load_predictions` | `centers` (N, 3), `youngs_modulus` Pa, `poisson_ratio`, `density` kg/m^3, `transform_center`, `transform_scale`, `h`; canonical Blender frame | 11 |
| `J/run/vomp/work/` | VoMP through `vomp_run.run_glb` | nothing in HARPOR | VoMP's renders, render geometry, voxels and image features | 11 |
| `J/run/parts.glb` | `split_parts.py` | `stage.finish`, `agent_step` (original of the session), `steps.next_glb`, `physics_auto` align without an agent, `jobs package`, server file route | one mesh object per found part, root nodes without transforms, named by link name | 10 |
| `J/run/parts.json` | `stage.finish` (done marker of the `parts` stage, written last) | `agent_step` (copied into the session), `jobs package`, server file route | version 1, frame W, glb, glb_sha256, noun, base, source, agent, model, parts, requirements, seams, split, warnings | 10 |
| `J/run/parts/.tmp_sam3/` | `part_masks` | none (renamed to sam3 at the end) | temporary output folder; a rerun replaces sam3/ as a whole | 10 |
| `J/run/parts/faces.npz` | `vote.run` or `vote.whole` (written under .tmp_faces.npz, then renamed) | `split_parts.py`, `stage.finish` | part int32 (F,), names str (P,) base first, centroids float64 (F, 3) in W, score float32 (F,) | 10 |
| `J/run/parts/sam3/<slug>/<view>_<k>.png` | `harpor.stage_a.part_masks` | `vote.instances` | instance k (by score, from 0) of a part in a view; mode L, 0 or 255, photo size | 10 |
| `J/run/parts/sam3/check/<view>.jpg` | `part_masks` | server GET /parts (`checks`), file route | photo with every instance tinted (0.35), outlined, labelled "<slug> <k>: <score>"; long side at most 1,600 px; JPEG quality 90 | 10 |
| `J/run/parts/sam3/part_masks.json` | `part_masks` | `vote.instances` | model, revision, transformers, torch, device, load_seconds, threshold 0.4, mask_threshold 0.5, seconds, peak_gib, views, size_wh, parts [{name, slug, instances, views {view: [{index, score, box_xyxy, mask_px, file}]}}], not_found | 10 |
| `J/run/parts/split.log` | `stage.split` (Blender output) | the user | log of the Blender split; named in every split error | 10 |
| `J/run/parts/split_report.json` | `split_parts.py` | `stage.split`, `stage.finish` | faces_in, faces_npz, mapping (order or nearest), unmatched, welded_vertices, custom_normals_cleared, parts [{name, faces, cap_faces, holes, open_seam_edges, fill}], names_again, warnings, seconds | 10 |
| `J/run/parts/vote.json` | `vote.run` or `vote.whole` | `stage.finish`, stage printout | base, names, clusters, dropped_instances, views, counts {faces, instances, unseen, propagated, relabelled, absorbed}, settings, warnings, seconds | 10 |

## The agent folder J/agent

| Path | Written by | Read by | Content | Ch. |
|---|---|---|---|---|
| `J/agent/evidence.json` | `agent_step.publish_evidence` (in a `finally`) | web app, `results.zip` | `S/control/evidence.json`, scrubbed and finite; absent for a session without rounds | 7 |
| `J/agent/result.json` | `agent_step.run` | web app, `steps.agent_glb`, `steps.skip`, packaging | `S/result.json` with every API key replaced by `[redacted API key]` and every non-finite number as null | 7 |

## The agent session folder J/agent/s

| Path | Written by | Read by | Content | Ch. |
|---|---|---|---|---|
| `J/agent/s/` | `controller.prepare_session` | controller, helpers, `steps.agent_glb` | the session folder S; deleted and made again at each try of the stage | 7 |
| `J/agent/s/control/agent.json` | `prepare_session` | `agent_info`, `run_container_session` | `{agent, model, effort}` | 7 |
| `J/agent/s/control/budget.json` | `tools.start_budget` (from `run_agent`) | `tools.time_left`, `tools._extend_budget` | `{started_at, budget_s}` of the current round | 7 |
| `J/agent/s/control/candidate.log` | `build_candidate` | people | Blender log of `make_candidate.py` | 7 |
| `J/agent/s/control/candidates/vNN/candidate.glb` | `store_candidate` | `validate.check`, `ranking`, `select_candidate`, `steps.agent_glb` | read-only copy (mode 0444) of a round's pick | 7 |
| `J/agent/s/control/candidates/vNN/report.json` | `store_candidate`, `check_round` | `stored_candidates`, `evidence` | `{version, round, kind, glb, from, sha256, source, agent_verdict, reason, limitations, report}` | 7 |
| `J/agent/s/control/events.jsonl` | `tools.log_event` (every helper), controller (`round_start`) | `tools.read_events`, `round_events`, controller (`deadline`, `select_deliverable`, result counts) | one JSON object per line: `time` (Unix s), `event`, and the event's fields (table in the chapter) | 8 |
| `J/agent/s/control/evidence.json` | `evidence.write` (after every round, and with the choice) | `agent_step.publish_evidence` | evidence version 4 (keys in the chapter) | 7 |
| `J/agent/s/control/exports/NNN.glb, NNN.json` | `tools.export_glb` (`os.replace` from staging) | `review`, `review_articulation`, `simulate`, export cache, `lidar_geometry` | host's copy of each export; read-only for the helpers' Blender, invisible to the agent | 8 |
| `J/agent/s/control/hulls/` | `sim_check`, `supervise` | `sim_check`, `supervise` | convex decomposition cache (`HARPOR_HULL_CACHE`) shared by the host check and the judge | 9 |
| `J/agent/s/control/hulls/<sha256>.npz` | `mjcf.convex_parts` | `mjcf.convex_parts` | cached CoACD hulls: `n`, `v0`, `f0`, `v1`, `f1` and so on | 11 |
| `J/agent/s/control/lidar/baseline.json` | `lidar_geometry.baseline` | `review_outputs`, `_evaluate`, `evidence.lidar` | version, surfaces_version, key, glb_sha256, diagonal_m, mode, alignment, regions, surfaces, unobserved, views, silhouettes | 9 |
| `J/agent/s/control/lidar/baseline.npz` | `lidar_geometry.baseline` | `review_outputs`, `_evaluate` | ray_region, ray_patch, ray_band, ray_surface, use, face_region | 9 |
| `J/agent/s/control/lidar/evidence.npz` | `lidar_geometry.freeze` | `lidar_geometry.load_evidence` | arrays ray, view, row, origin (W, m), end (W, m), pixel, flags, group, verify, keep, weight | 9 |
| `J/agent/s/control/lidar/manifest.json` | `lidar_geometry.freeze` | `validate.check`, `lidar_geometry.*`, `controller.lidar_mode`, `evidence.lidar`, `controller.run_session` | version, status, reason, kind, settings, mode {requested, effective}, views, groups, split, key, evidence_sha256 | 9 |
| `J/agent/s/control/lidar/masks/NNN.png` | `lidar_geometry.freeze` | `lidar_geometry.silhouettes` | host copies of the session's masks | 9 |
| `J/agent/s/control/lidar/scores/<digest24>.npz` | `lidar_geometry.cached_score` | `lidar_geometry.cached_score` | score arrays err, hit, tri, cos, front, range per ray | 9 |
| `J/agent/s/control/manifest.json` | `controller.prepare_session` | `tools.manifest` (mode, views) | copy of `input/manifest.json`; `mode` refinement or articulation | 8 |
| `J/agent/s/control/parts.json` | `controller.prepare_session` | `tools.reserves` (through `validate.requirements`) | host copy of the parts record; requirements with `status`, `reserve`, `parent`, `id` | 8 |
| `J/agent/s/control/physics/config.json` | `physics_review.prepare` | `supervise.run`, `physics_review.simulation_summary` | `predictions`, `up`, `articulated`, `agent`, `effort`, `key_file` | 11 |
| `J/agent/s/control/physics/initial/` | `physics_review.prepare` | `physics_review.prepare` | properties on `S/original.glb` (`summary.json`, `links/`) | 9 |
| `J/agent/s/control/physics/summary.json` | `physics_review.prepare` | `supervise.run` | VoMP's summary from `run/vomp/summary.json` | 11 |
| `J/agent/s/control/physics/voxels_00.npz` | `physics_review.prepare` | `supervise.run`, `simulation_summary` | the prediction set in W: `centers`, `youngs_modulus`, `poisson_ratio`, `density` | 11 |
| `J/agent/s/control/physics/voxels_NN.npz` | `physics_review.prepare` | `simulation_summary`, `supervise` | VoMP whole-object predictions | 9 |
| `J/agent/s/control/physics_checks/<sha16>/` | `supervise.run`; `physics_review.check` adds `intervals.json` and `simulation.log` | `physics_review.check` | `aligned.glb`, `aligned.json`, `links/`, `summary.json`, `voxels.npz` or `vomp/`, `settling/`, `motion/`, `test_NN.gif`, `sheet.jpg`, `report.json` | 11 |
| `J/agent/s/control/physics_checks/<sha16>/answer_1.txt, answer_2.txt` | `physics_review.judge` | people | each model answer, scrubbed of keys | 9 |
| `J/agent/s/control/physics_checks/<sha16>/intervals.json` | `physics_review.check` | `supervise` | achieved intervals | 9 |
| `J/agent/s/control/physics_checks/<sha16>/judge.jpg` | `physics_review.judge` | sent to the model | photo of view 0 above the sheet | 9 |
| `J/agent/s/control/physics_checks/<sha16>/judgment.json` | `physics_review.check` | people | outcome, reason, findings, agent, attempts, evidence, clips, asset_sha256, seconds | 9 |
| `J/agent/s/control/physics_checks/<sha16>/report.json` | `supervise` | `physics_review.check` | asset_sha256, materials, dynamics, settling, fixed_base, sheet, clips | 9 |
| `J/agent/s/control/physics_checks/<sha16>/sheet.jpg, test_NN.gif` | `supervise` | `physics_review.judge`, `check` | contact sheet (4 frames per row) and one clip per row | 9 |
| `J/agent/s/control/physics_checks/<sha16>/simulation.log` | `physics_review.check` | people | output of `supervise` | 9 |
| `J/agent/s/control/previews.log` | `controller.make_previews` | people | gets the line "lidar baseline failed: ..." on a baseline failure | 9 |
| `J/agent/s/control/ranges.json` | `validate.pin` | `validate.check`, `validate.floors_hold` | per joint, key "link name, vertical bar, joint type": the widest `[l0, h0]` at a round's end | 9 |
| `J/agent/s/control/rounds.json` | `prepare_session(rounds=True)` | `has_rounds` | `{"max_builds": 3}`; its presence turns the rounds on | 7 |
| `J/agent/s/control/staging/` | helper Blender (`export_glb.py`) | `tools.export_glb` | where Blender writes an export first | 7 |
| `J/agent/s/control/staging/NNN.glb, NNN.json` | `blender/export_glb.py` | `tools.export_glb` (read once, then moved) | the export and its report before the host moves them; removed before each export | 8 |
| `J/agent/s/control/tmp*.glb` | `tools.host_file` (`NamedTemporaryFile`) | `controller.check_size` (in `finish`), `tools.link_meshes` (in `review_articulation`) | temporary copy of the hashed bytes; deleted after use | 8 |
| `J/agent/s/control/validate/, ranges.json, hulls/, lidar/, physics/, physics_checks/` | `validate`, `lidar_geometry`, `physics_review` | the host's checks | described by agent G | 7 |
| `J/agent/s/control/validate/<sha16>/` | `validate.run_sim`, `sim_check` | `validate` | `model.glb`, `intervals.json`, `sim/` (`summary.json`, `mjcf/`, `report.json`), `sim.log`, `properties/` | 11 |
| `J/agent/s/control/validate/<sha16>/candidate.glb` | `validate.check` | every step of the host check | the host's copy of the candidate, named by the first 16 hex characters of its sha256 | 9 |
| `J/agent/s/control/validate/<sha16>/intervals.json` | `validate.run_sim` | `harpor.physics.sim_check` | `{link: [lower, upper]}` of the achieved clearance intervals | 9 |
| `J/agent/s/control/validate/<sha16>/model.glb` | `validate.run_sim` | `harpor.physics.sim_check` | the copy with joints marked with frame S, keeping frame W's numbers | 9 |
| `J/agent/s/control/validate/<sha16>/properties/` | `physics_review.simulation_summary` | `sim_check --summary` | VoMP materials moved onto the links (`summary.json`, `links/`), only with the judge set up | 9 |
| `J/agent/s/control/validate/<sha16>/report.json` | `validate.check` | `validate.check` (cache) | the cached report with its `key`, absent after a failed step | 9 |
| `J/agent/s/control/validate/<sha16>/sim.log` | `validate.run_sim` | people | output of the MuJoCo subprocess | 9 |
| `J/agent/s/control/validate/<sha16>/sim/` | `harpor.physics.sim_check` | `validate.run_sim` | `report.json` (asset_sha256, joints with states, findings), `summary.json`, `mjcf/` | 9 |
| `J/agent/s/original.glb` | `prepare_session` | `check_size`, `select_deliverable`, `validate.check`, `surface.compare`, `evidence.diagonal`, `tools.finish` | the controller's copy of `J/run/posed.glb` or `J/run/parts.glb`; no agent container sees it | 7 |
| `J/agent/s/original.glb, S/work/original/original.glb` | `controller.prepare_session` | controller, agent | copies of run/parts.glb (S = J/agent/s) | 10 |
| `J/agent/s/result.json` | `run_session`, then `run_container_session` (adds `key_found_in`) | `agent_step` | the result record (keys in the chapter) | 7 |
| `J/agent/s/session/claude.jsonl` | `claude_agent.Log` | `claude_usage`, `shell_commands` | Claude log: `start`, `request`, `retry`, `response`, `tool_result`, `end` lines | 7 |
| `J/agent/s/session/claude_stdout.log` | `claude_agent` standard output | people | short trace of turns, blocks and tool results | 7 |
| `J/agent/s/session/codex.jsonl` | Codex (`--json` on standard output) | `shell_commands`, `network_commands` | Codex event log | 7 |
| `J/agent/s/session/codex_home/config.toml` | `prepare_session`, `start_round` | Codex (`CODEX_HOME`) | copy of `harpor/agent/codex/config.toml` | 7 |
| `J/agent/s/session/last_message.txt` | Codex (`-o`) | people | Codex's last message | 7 |
| `J/agent/s/session/prompt.txt` | `prepare_session`, `physics_review.prepare` (appends), `start_round` | Codex (standard input), `claude_agent` | the round's prompt | 7 |
| `J/agent/s/session/rounds/NN/` | `start_round` | `round_logs` | logs and prompt of earlier round NN | 7 |
| `J/agent/s/session/stderr.log` | `run_agent` | people | the agent's standard error | 7 |
| `J/agent/s/session/system.md` | `prepare_session` | people | copy of `harpor/agent/claude/SYSTEM.md`, the record | 7 |
| `J/agent/s/work/.candidate.sculpt-<pid>.blend` | `lidar_sculpt.py` | `lidar_sculpt.py` | temporary save, moved over `candidate.blend` | 9 |
| `J/agent/s/work/add_part/NNN.json` | `blender/add_part.py` | `tools.add_part` | `ok`, `error`, `name`, `source`, `warnings`, `part`, `rest`, `pieces`, `area`, `share_of_source`, `share_of_object`, `box`, `links`, `seconds` | 8 |
| `J/agent/s/work/add_part/NNN.log, NNN_before.blend` | `tools._cut_run` | agent | Blender log, and the scene before the cut (undo by copying it over `candidate.blend`) | 8 |
| `J/agent/s/work/AGENTS.md` | `prepare_session`, `start_round` | Codex CLI | the Codex manual (Codex sessions only) | 7 |
| `J/agent/s/work/candidate.blend` | `make_candidate.py`, then the agent, `set_joint.py`, `add_part.py`, `move_faces.py` | `export_glb.py`, the helpers | the agent's Blender scene, images packed | 8 |
| `J/agent/s/work/checkpoints/NNN-<receipt>.glb` | `tools.checkpoint` | `controller.select_deliverable` | read-only copy (mode 0444) of a reviewed GLB | 8 |
| `J/agent/s/work/checkpoints/NNN-<receipt>.json` | `tools.checkpoint` | agent | `receipt`, `glb`, `sha256`, `status` (`needs_review`), `defect`, `time` | 8 |
| `J/agent/s/work/evidence/physics_<sha16>/` | `physics_review.check` | the next agent | copies of the sheet and the clips | 9 |
| `J/agent/s/work/evidence/round_NN.json` | `controller.check_round` | the next agent | the round report of `validate.round_report` | 9 |
| `J/agent/s/work/exports/NNN.glb, NNN.json` | `tools.give` (through `put`) | agent, `checkpoint`, `finish`, controller | agent's copy of the export and its report | 8 |
| `J/agent/s/work/exports/NNN.log` | `tools.export_glb` | agent | Blender log of export NNN | 8 |
| `J/agent/s/work/finish.json` | `tools.finish` | agent (the controller reads the `finish` event) | `receipt`, `verdict`, `reason`, `limitations`, `glb`, `sha256`, `time` | 8 |
| `J/agent/s/work/input/images/NNN.ext` | `prepare_session` | agent, `review.py` | photo of view NNN (three digits, source suffix) | 7 |
| `J/agent/s/work/input/lidar/` | `lidar_geometry.freeze` | agent, `lidar_sculpt` | fitting returns and a small manifest | 7 |
| `J/agent/s/work/input/lidar/fitting.npz` | `lidar_geometry.freeze` | the agent | ray, view, origin, end, pixel of the kept fitting rays | 9 |
| `J/agent/s/work/input/lidar/manifest.json` | `lidar_geometry.freeze` | the agent | frame, mode, kind, files, sign, fitting_views, reserved_views ("kept by the host"), rays | 9 |
| `J/agent/s/work/input/manifest.json` | `prepare_session` | agent, helpers | the input manifest | 7 |
| `J/agent/s/work/input/manifest.json (frame keys)` | `controller.prepare_session` | the agent | `frame`, `glb_axes`, `w_from_gltf` (= `W_FROM_GLTF`), `cameras`, `units` ("meters" or "relative: one unknown scale shared by all views"), `views` | 2 and 3 |
| `J/agent/s/work/input/manifest.json, S/control/manifest.json` | `controller.prepare_session` | agent, controller | mode "articulation", parts "input/parts.json", source line ("split into parts by SAM 3 part masks" or "not split: one part object ...") | 10 |
| `J/agent/s/work/input/masks/NNN.ext` | `prepare_session` | agent, `review.py`, `lidar_geometry` | mask of view NNN | 7 |
| `J/agent/s/work/input/parts.json` | `prepare_session` | agent | the part list (articulation) | 7 |
| `J/agent/s/work/input/physics.json` | `physics_review.prepare` | agent | VoMP properties on the input mesh (articulation with the judge) | 7 |
| `J/agent/s/work/joints.json` | `tools.set_joint` | agent | `joints`, `links`, `holders`, `problems`, and `root`, `fixed_base`, `loose` for a valid tree | 8 |
| `J/agent/s/work/move_faces/NNN.json` | `blender/move_faces.py` | `tools.move_faces` | `ok`, `error`, `source`, `target`, `warnings`, `moved`, `area`, `share_of_source`, `after`, `links`, `seconds` | 8 |
| `J/agent/s/work/move_faces/NNN.log, NNN_before.blend` | `tools._cut_run` | agent | Blender log and the scene before the move | 8 |
| `J/agent/s/work/original/original.glb` | `prepare_session` | agent, `make_candidate.py`, `make_previews` | the agent's writable copy of the original | 7 |
| `J/agent/s/work/original/previews/` | `make_previews`, `lidar_geometry.baseline` | agent | renders under each input camera and 6 orbit views, `sheet.png`, `lidar/` | 7 |
| `J/agent/s/work/original/previews/ (viewNN_original.png, orbitN_original.png, sheet.png, review.json)` | `review.py` through `controller.make_previews` | agent | previews of the original before the clock starts | 8 |
| `J/agent/s/work/original/previews/args.json` | `make_previews` | `review.py` | temporary arguments, removed after the render | 7 |
| `J/agent/s/work/original/previews/lidar/lidar_viewNN.png` | `lidar_geometry.baseline` | the agent | overlay of the original's signed errors per fitting view | 9 |
| `J/agent/s/work/original/previews/lidar/summary.json` | `lidar_geometry.baseline` | the agent | agent summary: regions, surfaces, unobserved surfaces, alignment, non-reserved views | 9 |
| `J/agent/s/work/plan.md` | the agent in a planning round | the next agent | the plan | 7 |
| `J/agent/s/work/reviews/<receipt>/<view>_<asset>.png` | `review.py` | agent | one render per view (`viewNN`, `orbitN`, `detailN`) and asset (`original`, `candidate`) | 8 |
| `J/agent/s/work/reviews/<receipt>/args.json` | `tools.review` | `blender/review.py` | `root`, `out`, `clay`, `views`, `candidate` (host copy path), `original` (`work/original/original.glb`), `detail`, `tint` | 8 |
| `J/agent/s/work/reviews/<receipt>/blender.log` | `tools.review` | agent | Blender log of the render | 8 |
| `J/agent/s/work/reviews/<receipt>/lidar.json` | `tools._review_lidar` (`review_outputs`) | the agent, `lidar_sculpt.py` | agent summary with current fits, receipt, glb, sha256, blend_sha256, max_displacement_m, evidence_key, correspondences | 9 |
| `J/agent/s/work/reviews/<receipt>/lidar.json, lidar_viewNN.png` | `lidar_geometry.review_outputs` through `tools.review` | `lidar_sculpt`, agent | LiDAR fits of the review (chapter 9); only with LiDAR evidence | 8 |
| `J/agent/s/work/reviews/<receipt>/lidar_viewNN.png` | `tools._review_lidar` | the agent | overlay of the candidate's signed errors per fitting view | 9 |
| `J/agent/s/work/reviews/<receipt>/receipt.json` | `tools.review` | agent only (the host never reads it) | `receipt`, `glb`, `sha256`, `clay`, `cached`, `tint`, `sheet`, `review`, `time`, `lidar` | 8 |
| `J/agent/s/work/reviews/<receipt>/review.json` | `review.py` | `tools._command` (output), `tools._review_lidar`, agent | `clay`, `tint`, `views` (name, PNG names, `crop`, `scale`, `iou_<asset>`), `bbox`, `center_shift`, `extent_ratio` | 8 |
| `J/agent/s/work/reviews/<receipt>/sheet.png` | `review.py` | agent | the review sheet, at most 2048 px and 2,560,000 pixels | 8 |
| `J/agent/s/work/reviews_articulation/<receipt>/args.json` | `tools.review_articulation` | `blender/review_articulation.py` | `root`, `out`, `clay`, `views`, `candidate`, `links`, `orbit`, `states` (name, t, 4x4 motions per link) | 8 |
| `J/agent/s/work/reviews_articulation/<receipt>/receipt.json` | `tools.review_articulation` | agent only | `receipt`, `glb`, `sha256`, `clay`, `cached`, `joints`, `states`, `sheet`, `report`, `time` | 8 |
| `J/agent/s/work/reviews_articulation/<receipt>/render.json` | `review_articulation.py` | agent | `clay`, `states`, `views` (crop, scale, one PNG per state), `center`, `diagonal` | 8 |
| `J/agent/s/work/reviews_articulation/<receipt>/report.json` | `tools.review_articulation` | agent | `receipt`, `glb`, `sha256`, `states`, `tolerance`, `diagonal`, `samples_per_link`, `links`, `joints`, `seconds`; or `error` with empty `links` and `joints` | 8 |
| `J/agent/s/work/reviews_articulation/<receipt>/sheet.png, <view>_sK.png, blender.log` | `review_articulation.py`, tools | agent | renders of each state and the sheet | 8 |
| `J/agent/s/work/run_budget.json` | `tools.write_budget` (temp file and `os.replace`) | the agent only | `budget_s`, `started_at`, `started_at_iso`, `deadline`, `deadline_iso`, `excluded_s`, `exports`, `export_timeout_s`, `simulations`, `simulate_timeout_s`, `max_excluded_s`, and `round`, `kind` with rounds | 8 |
| `J/agent/s/work/sculpt/<R>-<patch>-<op>.json` | `lidar_sculpt.py` | the agent | pass report (op, counts, cap_m, moves, plane or kernel values, rollback) | 9 |
| `J/agent/s/work/sculpt/<R>-before.blend` | `lidar_sculpt.py` | the agent (rollback) | the reviewed scene, kept once per receipt | 9 |
| `J/agent/s/work/set_joint/NNN.json` | `blender/set_joint.py` (created exclusively) | `tools.set_joint` | `ok`, `error`, `child`, `previous`, `warnings`, `joints`, `links`, `holders`, `seconds` | 8 |
| `J/agent/s/work/set_joint/NNN.log` | `tools.set_joint` | agent | Blender log | 8 |
| `J/agent/s/work/set_joint/NNN_undo.json, NNN_undo.log` | `set_joint.py`, `tools.set_joint` | `tools.set_joint` | the undo run of a refused change | 8 |
| `J/agent/s/work/simulate/sNNN-<sha12>/report.json` | `tools.simulate` (`fileio.write_json`) | agent | copy of the `validate.check` report | 8 |

## The physics folder J/physics

| Path | Written by | Read by | Content | Ch. |
|---|---|---|---|---|
| `J/physics/` | `physics_auto.align_job`, mode 0700 on creation | all physics stages | removed by a retry from `align` or an earlier stage | 11 |
| `J/physics/aligned.glb` | `harpor.physics.align` | material transfer, `mjcf`, `usd`, `urdf`, package | the GLB in frame S under the node `gravity_align`, binary chunk unchanged | 11 |
| `J/physics/aligned.glb, J/physics/aligned.json` | `physics.align` | mjcf, usd, urdf, material transfer | frame S copy, node `gravity_align` with `gltf_matrix(T_s_from_w)`, and `T_s_from_w` in the JSON | 2 and 3 |
| `J/physics/aligned.json` | `harpor.physics.align` | `steps.done("align")`, `transfer_job`, `estimate_step.extent`, turntable | `source`, `up_near`, `T_s_from_w`, `up_in_w`, `camera_tilt_deg`, `pca_eigenvalues`, `extent_s`, `min_s`, `max_s`, `joints`, `links`, `fixed_base` | 11 |
| `J/physics/estimate_views.jpg` | `estimate_step.views_image` | `steps.done("estimate")`, the model request | grid of up to 4 photos in 2 columns, JPEG quality 90 | 11 |
| `J/physics/links/<link>.glb` | `harpor.physics.align --links-out` (align stage of an articulated job) | `harpor.physics.material_transfer` | one GLB per link (owned by agent I) | 10 |
| `J/physics/mjcf/<name>.xml` | `harpor.physics.mjcf` | MuJoCo | the object model | 11 |
| `J/physics/mjcf/assets/` | `harpor.physics.mjcf` | MuJoCo, `usd`, `urdf` | `visual_<k>.obj`, `texture_<k>.png`, `collision_<j>.obj`, `collision_<link>_<j>.obj` | 11 |
| `J/physics/mjcf/mjcf.json` | `mjcf` stage | Results rows Links, Base, Joint of, Mass | `links`, `root`, `fixed_base`, `joints`, `welded`, `inertial` | 13 |
| `J/physics/mjcf/scene.xml` | `harpor.physics.mjcf` | MuJoCo viewer, `mjcf.check` | floor, light and the include of `<name>.xml` | 11 |
| `J/physics/summary.json` | `material_transfer.transfer`; `estimate_step` adds keys | `mjcf`, `usd`, `urdf`, `steps.done`, package, browser | materials, `rigid_body`, `links`, `links_skipped`, `friction`, `estimate` | 11 |
| `J/physics/up.json` | `align` stage | `turntable.source`, package | `hint`, `info`, `glb` (the GLB that physics used), `glb_rule` | 12 |
| `J/physics/urdf/meshes/` | `harpor.physics.urdf` | `model.urdf` | `link_<i>.obj`, `link_<i>.mtl`, texture PNGs, collision OBJs | 11 |
| `J/physics/urdf/model.urdf` | `harpor.physics.urdf` | robotics tools | the robot description | 11 |
| `J/physics/urdf/urdf.json` | `harpor.physics.urdf` | `steps.done("urdf")` | the build report and `checked` | 11 |
| `J/physics/usd/<name>.usd` | `harpor.physics.usd` | Isaac Sim | the asset, a binary crate file | 11 |
| `J/physics/usd/scene.usda` | `harpor.physics.usd` | Isaac Sim | physics scene, ground, lights, the asset at `start_z` | 11 |
| `J/physics/usd/textures/` | `harpor.physics.usd` | the asset | `texture_<k>.png` and `mr_<k>.png` | 11 |
| `J/physics/usd/usd.json` | `harpor.physics.usd` | `steps.done("usd")` | the build report and `checked` | 11 |
| `J/physics/vomp/<link>/summary.json` | `material_transfer.transfer`, articulated job | `combine_links` | the summary of one link | 11 |
| `J/physics/vomp/<link>/voxels.npz` | `material_transfer.transfer`, articulated job | `combine_links` | the voxels of one link | 11 |
| `J/physics/voxels.npz` | `material_transfer.transfer`, rigid job only | nothing downstream | `centers`, `h`, `youngs_modulus`, `poisson_ratio`, `density` in S | 11 |

## Other folders and files

| Path | Written by | Read by | Content | Ch. |
|---|---|---|---|---|
| `$G/.cache/huggingface/ (hub cache)` | `setup/weights.sh`, first SAM 3D run | `masks`, `parts`, `da3`, SAM 3D | SAM 3 and DA3 weights, MoGe and DINOv2 | 2 and 3 |
| `$G/.cache/huggingface/token` | `setup/weights.sh` (umask 077) | huggingface_hub in the stages | Hugging Face Read token, no newline, mode 0600 | 2 and 3 |
| `$G/.cache/torch/, torch_extensions/, torch_extensions_vomp11/` | the stages | the stages | `TORCH_HOME` and the run-time extension builds (nvdiffrast plugin, VoMP) | 2 and 3 |
| `$G/Depth-Anything-3/` | `setup/mvsam3d.sh` (clone at 3d835ec) | `envs/da3` (editable), `da3` stage (`--da3-root`) | DA3 code | 2 and 3 |
| `$G/envs/web/, sam3d/, da3/, sam3seg/, vomp11/, mujoco/` | the setup scripts | `steps.command`, `start_slurm.sh`, `entrypoint.sh` | the six environments (five micromamba, `da3` a venv) | 2 and 3 |
| `$G/micromamba/` | micromamba (`MAMBA_ROOT_PREFIX`) | micromamba | package cache; the docker build removes `pkgs/` | 2 and 3 |
| `$G/MV-SAM3D/` | `setup/mvsam3d.sh` (clone at abb04b5) | `sam3d` stage (`--mv-root`) | MV-SAM3D code, not installed | 2 and 3 |
| `$G/sam-3d-objects/` | `setup/sam3d.sh` (clone at f91db41) | `sam3d` stage (`--sam3d-root`) | SAM 3D Objects code and `environments/default.yml` | 2 and 3 |
| `$G/sam-3d-objects/checkpoints/hf/pipeline.yaml` | `setup/weights.sh` | `setup/weights.sh` skip test, SAM 3D | marker of the SAM 3D Objects weights (13.2 GB) | 2 and 3 |
| `$G/sif/harpor-agent.sif` | `setup/agent.sh` | `steps.command` (`--sif`), `controller.container` | agent image: Node.js 24.21.0, Codex CLI 0.171.0, Blender 5.2.2, python3 | 2 and 3 |
| `$G/tools/micromamba` | `setup/common.sh` (latest linux-64 build, not pinned) | every setup script, the `vomp` stage command | the micromamba binary | 2 and 3 |
| `$G/VoMP/` | `setup/vomp11.sh` (clone at 641a22d) | `envs/vomp11` (editable), `vomp` stage (cwd) | VoMP code | 2 and 3 |
| `$G/VoMP/weights/vomp_1_1/inference.json` | `setup/weights.sh` | `setup/weights.sh` final listing, `vomp` stage | marker of the VoMP v1.1 weights | 2 and 3 |
| `$G/webapp_runs/server.log` | `start_slurm.sh` (redirect of the server, umask 077) | `start_slurm.sh` (last 20 lines on failure), the user | server output, holds the login token | 2 and 3 |
| `$HARPOR_DATA/cache/` | weights and stages through `/opt/harpor/.cache` | the stages | caches and `huggingface/token` (docker) | 2 and 3 |
| `$HARPOR_DATA/home/.config/harpor/` | server, the user | `run.local_key` | `webapp.json`, `openai.env`, `anthropic.env` (docker, `HOME=/data/home`) | 2 and 3 |
| `$HARPOR_DATA/runs/` | the web app (`WEBAPP_RUNS=/data/runs`) | the web app | job folders (docker) | 2 and 3 |
| `$HARPOR_DATA/tmp/` | `TMPDIR=/data/tmp` | tool server, sibling containers | socket folders (docker) | 2 and 3 |
| `$HARPOR_DATA/weights/sam-3d-objects/, weights/vomp/` | `setup/weights.sh` through the image links | `sam3d`, `vomp` | weights (docker) | 2 and 3 |
| `$TMPDIR/harpor-XXXX/tools.sock` | `ToolServer` | `harpor_tool.py` | the tool server's Unix socket; folder from `tempfile.mkdtemp`, removed after the session | 7 |
| `<demos>/.<name>.old/` | `add --force` | none | The replaced demo, deleted after the new folder is in place | 13 |
| `<demos>/.<name>.tmp/` | `add` | `add`, through `demo` | The new demo before its rename to `<demos>/<name>`; deleted on any error | 13 |
| `<demos>/<name>/aligned.glb` | `add`, from `J/physics/aligned.glb` or `--glb` (named `model.glb` when the source name is not valid) | The 3D view of the demo | The upright mesh, without Draco, KTX2 or outside `uri` | 13 |
| `<demos>/<name>/demo.json` | `demos.py add` | `demos.load`: the server at start, `site.py build`, `demos.py check` | Keys `version` (1), `title`, `order`, `video`, `poster`, `model`, `facts` (list of [label, value]), `downloads` | 13 |
| `<demos>/<name>/poster.jpg` | `add` (`poster`) | The demo's card and the video poster | The video's first frame, JPEG of quality 85 | 13 |
| `<demos>/<name>/results.zip` | `add` (`clean_zip`), from `J/results.zip` or `--zip` | The demo's download list | The job's zip with key shapes as `[key]` and machine paths as file names, at most 25 MiB | 13 |
| `<demos>/<name>/turntable.mp4` | `add`, from `J/turntable/turntable.mp4` or `--video` | The demos page video | The 360 video, H.264 in yuv420p, at most 25 MiB | 13 |
| `<demos>/placeholders.json` | The owner, by hand | `demos.placeholders` | `{"version": 1, "placeholders": [...]}`, 1 to 12 titles of the "Coming soon" cards | 13 |
| `<site>/.harpor-gallery` | `site.py build` | `site.py build` | Empty marker of an earlier gallery build | 13 |
| `<site>/.nojekyll` | `site.py build` | GitHub Pages | Empty marker that turns off Jekyll | 13 |
| `<site>/_headers` | `site.py build` | Cloudflare Pages | CSP, Referrer-Policy, Strict-Transport-Security, X-Content-Type-Options, Permissions-Policy, and the cache rule of `/static/vendor/*` | 13 |
| `<site>/demos/<name>/<file>` | `site.py build` | The public pages | Copies of every listed demo file | 13 |
| `<site>/help.html` | `site.py build` | The static host | `static/help.html` with relative links and the CSP and referrer meta tags | 13 |
| `<site>/index.html, <site>/demos.html` | `site.py build` | The static host | The public demos page, the same bytes in both files | 13 |
| `<site>/static/style.css, <site>/static/demos.js` | `site.py build` | The public pages | Copies of the app's files | 13 |
| `<site>/static/vendor/model-viewer-4.4.0.min.js, <site>/static/vendor/licenses/*.txt` | `site.py build`, after the SHA-384 test | The public demos page | The pinned viewer and its two license texts | 13 |
| `RUNS/.runner.json` | `Runner._claim` | `Runner._claim` of a later Runner, `holder_alive`, `Runner.shutdown` | `pid`, `host`, `slurm_job`, `started`, `id` (16 hex); mode 0600 | 12 |
