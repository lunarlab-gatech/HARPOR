# Facts of agent B: inputs and Stage A

## Files

| Path | Written by | Read by | Content |
|---|---|---|---|
| `J/video/<name>` | server upload (`PUT /api/upload`) | `video.py`, `rosbag.py`, `stray.py`, `lidar.py` | the uploaded video, bag or zip, mode 0600 |
| `J/video/<name>.part` | server upload | none | the upload while it streams, renamed at the end |
| `J/video/stray/export/` | `stray.unpack`, first in the `frames` stage | `stray.py`, `video.py`, `lidar.py` | the unpacked export: `rgb.mp4`, `odometry.csv`, `camera_matrix.csv`, `imu.csv`, `depth/NNNNNN.png`, `confidence/NNNNNN.png` |
| `J/video/stray/.unpacked.json` | `stray.unpack` | `stray.unpack` | `{bytes, mtime_ns, root, members}`, the done marker of the unpack |
| `J/video/stray/.tmp/` | `stray.unpack` | none | the members while they stream, renamed to `export/` |
| `J/frames/topics.json` | `video topics` | runner (`_has_topic`, `steps.guard`), server, `jobs.lidar_settings`, `lidar.py` | `{topics, skipped, lidar, lidar_skipped, tf}` |
| `J/frames/topic_previews/<i>.jpg` | `video topics` | browser page | the middle message of topic i, long side 320 px, JPEG quality 85 |
| `J/frames/meta.json` | `video analyze` | server, `video extract`, `views select`, `lidar.py` | probe facts, per-frame `times`, `lv`, `rel`, `luma`, `clip_hi`, `clip_lo`, and `candidates`, `thumbs`, `thumb_size`, `preview` |
| `J/frames/thumbs/<idx>.jpg` | `video analyze` | browser page | a thumbnail, long side at most 320 px, JPEG quality 80 |
| `J/frames/stamps.json` | `video analyze`, rosbag only | `lidar.py` | `{topic, clock, header_ns, log_ns}`, index i = frame i |
| `J/frames/preview.mp4` | `video analyze` (`Preview`) | server (`preview_of`), browser | H.264 preview, long side at most 640 px, mean rate at most 15 fps |
| `J/frames/.tmp_preview.mp4` | `video analyze` | none | the preview while it encodes |
| `J/frames/pool.json` | `video extract` | `views select`, server, `steps.done` | `{pool, names, picks}` |
| `J/frames/undistort.json` | `video extract`, undistort jobs only | `lidar.py`, `steps.done` | `{version, K, size, source, calibration_sha256, covered}` |
| `J/scene/images/f<idx:05d>.png` | `video extract` | `sam3_masks`, `mvsam3d prep`, `lidar.py` | the pool frames, full size, upright |
| `J/scene/sam3_<slug>/<name>.png` | `sam3_masks` | `mvsam3d prep` | the mask, L mode, 0 or 255, photo size |
| `J/scene/sam3_<slug>/sam3.json` | `sam3_masks` | `steps.done`, `steps.guard`, `views.measure`, server | instances, picks, warnings and model facts of every photo |
| `J/scene/sam3_<slug>/check/<name>.jpg` | `sam3_masks` | browser review page | the photo with every instance outlined, picked ones in green |
| `J/pool/input/images/<name>.png` | `mvsam3d prep` | `mvsam3d da3`, `views.py`, `lidar.py`, `steps.done` | the pool views at one size, RGB |
| `J/pool/input/object/<name>.png` | `mvsam3d prep` | `views.build_run` | a white RGBA image with the mask as alpha |
| `J/pool/masks/<name>.png` | `mvsam3d prep` | `views.measure`, `views.build_run`, `lidar.py` | the mask at prep size, L mode |
| `J/pool/prep.json` | `mvsam3d prep` | `steps.done`, `lidar.py`, `lidar_scale.py` | `{scene, mask_prompt, max_side, aspect, views}` with the crop boxes |
| `J/pool/da3_output.npz` | `mvsam3d da3` | `views.py`, `lidar.py`, `steps.done` | raw DA3 arrays of all pool views (see Terms) |
| `J/pool/lidar.json` | `lidar` stage (agent D) | `views.metric_scale`, `views.metric_record` | the LiDAR scale record: `ok`, `s`, `reason`, `combine` |
| `J/selection.json` | `views select` | runner, server `/selection` | `ok`, picks, candidates, coverage, spacing, ring, footprint, metric_scale, warnings |
| `J/run/input/images/<i>.png` | `views.build_run` | `mvsam3d sam3d`, `mvsam3d place`, agent | view i |
| `J/run/input/object/<i>.png` | `views.build_run` | MV-SAM3D loader | the mask of view i as alpha |
| `J/run/masks/<i>.png` | `views.build_run` | `mvsam3d place`, agent | the mask of view i |
| `J/run/prep.json` | `views.build_run` | `agent_step.py`, `lidar.py` | `{source, metric_scale, views: [{name, pool_name, frame}]}` |
| `J/run/da3_output.npz` | `views.build_run` | `mvsam3d sam3d`, `mvsam3d place`, `align`, `steps.done` | the DA3 arrays of the picks, times s with LiDAR, plus `metric_scale` |
| `J/run/lidar/<i>.glb` | `views.build_run` | server, browser Inputs tab | the LiDAR points of view i |
| `J/run/lidar/geometry/<i>.npz` | `views.copy_geometry` | agent stage | the measured LiDAR returns of view i |
| `J/run/lidar/geometry/index.json` | `views.copy_geometry` | agent stage | `{version, kind, profile, pool_index_sha256, metric_scale, views}` |
| `J/run/canonical.glb` | `mvsam3d sam3d` | `mvsam3d place`, `vomp` stage | the textured mesh in the canonical frame of SAM 3D |
| `J/run/splat.ply` | `mvsam3d sam3d` | no HARPOR code | the Gaussians of the generation |
| `J/run/pose.json` | `mvsam3d sam3d` | `mvsam3d place`, `steps.done` | the pose from the canonical frame to view 0's camera |
| `J/run/cameras.json` | `mvsam3d place` | `mvsam3d.session_views`, `agent_step.py`, `estimate_step.py`, `parts/vote.py`, `agent/lidar_geometry.py` | per view: `name`, `K`, `w2c`, `width`, `height`, `image`, `mask` |
| `J/run/posed.glb` | `mvsam3d place` | agent, physics, server | the mesh in frame W, with glTF axes |
| `J/run/overlay_<i>.png` | `mvsam3d place` | server, browser | the silhouette in red over view i, with the mask outline in green |
| `J/run/placement.json` | `mvsam3d place` | `steps.skip`, `steps.done`, `agent_step.py`, `material_transfer.py`, server | the fits, the checks, the poses and the units |

## Environment variables

| Name | Default | Read by | Meaning |
|---|---|---|---|
| `HF_HOME` | `$G/.cache/huggingface`, set by the stage scripts | transformers in `masks`, DA3 and SAM 3D | the Hugging Face cache with the weights |
| `TORCH_HOME` | `$G/.cache/torch` | torch in `prep`, `da3`, `sam3d`, `place` | the torch cache |
| `TORCH_EXTENSIONS_DIR` | `$G/.cache/torch_extensions` | the nvdiffrast plugin build | keeps the build out of the home folder |
| `OMP_NUM_THREADS` | 16 unless the server's environment sets it | numeric libraries | the CPU threads |
| `CONDA_PREFIX` | `$G/envs/sam3d` in the scripts, else `sys.prefix` (`mvsam3d.sam3d`) | SAM 3D `notebook/inference.py` | read at import |
| `CPATH` | `$G/envs/sam3d/targets/x86_64-linux/include` | the nvdiffrast build | the CUDA headers |
| `LIBRARY_PATH` | `$G/envs/sam3d/targets/x86_64-linux/lib:$G/envs/sam3d/lib` | the nvdiffrast build | the CUDA libraries |
| `PATH` | `$G/envs/sam3d/bin` first | the Stage A scripts | the tools of `envs/sam3d` |
| `PYTHONUNBUFFERED` | 1 | every stage | `PROGRESS` lines reach the log at once |
| `HARPOR_ROOT` | `~/harpor` | `steps.config_from_env` | G in the stage scripts |
| `WEBAPP_RUNS` | `$G/webapp_runs` | `steps.config_from_env` | the folder of the job folders |
| `TORCH_CUDA_ARCH_LIST` | not set by any stage | nvdiffrast, which clears it | nvdiffrast builds for the visible GPUs |

## Private files and folders

| Path | Mode | Content |
|---|---|---|
| `J/video/<name>` | 0600 | the upload, created as `<name>.part` with mode 0600 |
| `J/video/stray/` | 0700 | the unpack folder, created by `stray.unpack` |
| `J/video/stray/.tmp/` | 0700 | the members while they stream |
| `J/video/stray/export/` files | 0600 | each extracted member, created with `O_EXCL`; its folders 0700 |
| `J/frames/`, `J/frames/thumbs/`, `J/frames/topic_previews/` | 0700 | created by `video.py` |
| `J/scene/images/` | 0700 | created by `video extract` |

## Constants

| Name | Value | File | Meaning |
|---|---|---|---|
| `VIDEOS` | `.mp4 .mov .m4v .avi .mkv .webm` | `jobs.py` | video suffixes |
| `BAGS` | `.bag .mcap .db3` | `jobs.py` | rosbag suffixes |
| `STRAY` | `.zip` | `jobs.py` | Stray Scanner suffix |
| `MAX_UPLOAD` | 20 GB | `server.py` | the largest upload |
| `FREE_FACTOR` | 2.2 for a zip, else 1.2, plus 2 GB | `server.py` | free space an upload needs |
| upload name length | 1 to 200 characters | `server.py` | the `name` query |
| prompt length | 1 to 60 characters, one letter or digit | `server.py` | the object noun |
| `n_views` | 2 to 12, default 6 | `server.py`, `jobs.py` | auto mode's view count |
| manual picks | 2 to 12 frames | `server.py` | manual mode |
| `HDR` | 18 gives HLG, 16 gives PQ | `video.py` | color transfer to HDR name |
| `METRIC_WIDTH` | 960 px | `video.py` | analysis decode width |
| `THUMB_SIDE` | 320 px | `video.py` | thumbnail and topic preview long side |
| `MAX_THUMBS` | 600 | `video.py` | thumbnails for every frame up to this count |
| `PREVIEW_SIDE` | 640 px | `video.py` | preview long side at most |
| `PREVIEW_FPS` | 15 fps, 1% leeway | `video.py` | preview mean rate at most |
| `PREVIEW_TB` | `Fraction(1, 90000)` s | `video.py` | preview time base |
| `PREVIEW_GAP` | 180 ticks, 2 ms | `video.py` | minimum spacing of kept preview frames |
| `PREVIEW_CODEC`, `PREVIEW_OPTIONS` | libx264, crf 28, preset veryfast | `video.py` | preview encoder |
| preview keyframe interval | 2 s | `video.py` | `g` = round(2 × fps) |
| sharpness window | 0.5 s each side | `video.relative` | median for `rel` |
| clip thresholds | gray ≥ 250 and ≤ 5 | `video.frame_stats` | clipped pixels |
| candidate bins | round(2 × duration), clipped to 16 to 32 | `video.candidates` | one candidate per bin at most |
| central share of a bin | 60% | `video.candidates` | candidates never adjacent |
| candidate sharpness floor | `rel` ≥ 0.6 | `video.candidates` | blurred frames out |
| candidate exposure range | luma 30 to 225 | `video.candidates` | dark or bright frames out |
| snap window | 0.25 s | `video.snap` | manual picks move to the sharpest frame |
| thumbnail JPEG quality | 80 | `video.analyze` | thumbnails |
| topic preview JPEG quality | 85 | `video.topics` | topic previews |
| pool PNG compression | level 1 | `video.extract` | pool frames |
| `UNDISTORT_VERSION` | 1 | `steps.py` | version of `undistort.json` |
| `TYPES` | Image, CompressedImage | `rosbag.py` | camera message types |
| `DEPTH` | 16UC1, 32FC1, 16SC1, 64FC1 | `rosbag.py` | encodings refused as depth or float |
| `BYTES` | rgb8 3, bgr8 3, rgba8 4, bgra8 4, mono8 1, mono16 2, bayer_* 1 | `rosbag.py` | bytes per pixel of the readable encodings |
| `IMAGE_SEGMENTS` | image, image_raw, image_rect, image_color, image_mono, image_rect_color, image_rect_mono, compressed | `rosbag.py` | segments dropped to find the camera_info topic |
| `LIVOX_PACKAGES` | livox_ros_driver, livox_ros_driver2, livox_interfaces | `rosbag.py` | Livox types added to the typestore |
| `MIN_FOCAL` | 0.1 of the long side | `rosbag.py` | fx or fy below this is a placeholder |
| `ASPECT_TOL` | 0.01 | `rosbag.py` | aspect ratios that agree for a scaled matrix |
| `ORTHONORMAL_TOL` | 0.001 | `lidar_scale.py` | camera_info R accepted as a rotation |
| listing progress step | 0.02 of the bag span | `rosbag.image_topics` | progress callback |
| `FILES` | rgb.mp4, odometry.csv, camera_matrix.csv, imu.csv | `stray.py` | root files extracted |
| `FRAME_FILE` | `depth/` or `confidence/` plus six ASCII digits and `.png` | `stray.py` | frame images extracted |
| `ROOT` | `export` | `stray.py` | unpacked root under `J/video/stray` |
| `MAX_ENTRIES` | 200,000 | `stray.py` | zip entries at most |
| `DIR_MAX` | 64 MB | `stray.py` | central directory size at most |
| `METHODS` | stored, deflated | `stray.py` | compression methods accepted |
| `MAX_RATIO` | 200 | `stray.py` | member size over compressed size at most |
| `TOTAL_FACTOR`, `TOTAL_SLACK`, `TOTAL_MAX` | 4, 1 GB, 40 GB | `stray.py` | unpacked total at most min(4 × zip + 1 GB, 40 GB) |
| `CHUNK` | 1 MB | `stray.py` | streaming chunk |
| `OPEN` | `{"ignore_editlist": "1"}` | `stray.py` | FFmpeg option for `rgb.mp4` |
| `MIN_DEPTH_SHARE` | 0.5 | `stray.py` | depth images for at least this share of frames |
| `MAX_DISAGREE` | 0.2 | `stray.py` | warning when the agreement is under 0.8 |
| `MIN_TILT` | 0.1 | `stray.py` | up vector length in the image to vote |
| `DEPTH_UNITS` | 1000 | `stray.py` | depth PNGs hold millimetres |
| `MAX_DEPTH_PIXELS` | 2^20 | `stray.py` | depth image size at most |
| `MIN_CONF` | 2 | `stray.py` | ARKit high confidence |
| `Z_RANGE` | 0.1 to 5.0 m | `stray.py` | depth samples kept |
| `MAX_CAMERA_MATRIX` | 4096 bytes | `stray.py` | `camera_matrix.csv` size at most |
| depth aspect warning | 1% | `stray.probe` | depth and video aspect ratios |
| `MODEL` | `facebook/sam3` | `sam3_masks.py` | SAM 3 weights |
| SAM 3 thresholds | score 0.5, mask 0.5 | `sam3_masks.py` | instance and mask thresholds |
| padding box | `[0.5, 0.5, 1.0, 1.0]`, label −10 | `sam3_masks.py` | adds the CLS token |
| check image | long side 1600 px, tint 0.4, JPEG quality 90 | `sam3_masks.py` | `check/<name>.jpg` |
| mask threshold on read | gray above 127 | `place.load_mask` | object pixels |
| `DA3_MODEL` | `depth-anything/DA3NESTED-GIANT-LARGE-1.1` | `mvsam3d.py` | DA3 weights |
| `--max-side` | 1024 px | `mvsam3d.py` | prep output long side at most |
| `--process-res` | 504 | `mvsam3d.py` | DA3 processing resolution |
| `--seed` | 42 | `mvsam3d.py` | MV-SAM3D seed |
| MV-SAM3D steps | 50 and 25 | `mvsam3d.py` | stage 1 and stage 2 inference steps |
| entropy weighting | alpha 30.0, layer 6, step 0, min weight 0.001; sparse structure layer 9, alpha 30.0, warmup 1 | `mvsam3d.py` | `run_multi_view` settings |
| `fit_scale` search | 0.7 to 1.3 by 0.05, grown to 0.3 to 3.0, then 0.01 and 0.0025 | `mvsam3d.py` | scale fit |
| fit silhouette size | 384 px long side | `mvsam3d.py` | fits |
| check silhouette size | 512 px long side | `mvsam3d.py` | final IoU and overlays |
| `fit_pose` bounds | scale 0.5 to 2, shift 0.25 diagonals, rotation 20° | `mvsam3d.py` | pose fit |
| `fit_pose` steps | 0.05, 0.05 diagonals, 5°; floors 0.003, 0.003, 0.3° | `mvsam3d.py` | pose fit |
| `max_evals` | 400 | `mvsam3d.py` | pose fit evaluations |
| `rot_gain` | 0.005 | `mvsam3d.py` | rotation kept above this IoU gain |
| `min_gain` | 0.005 | `mvsam3d.py` | a fit is applied above this IoU gain |
| depth check samples | 300,000 | `mvsam3d.place` | surface samples |
| depth check share | 2% of the box diagonal | `mvsam3d.place` | `view0_depth_within_2pct_diag` |
| overlay tint | red 45% | `mvsam3d.place` | silhouette in `overlay_<i>.png` |
| `GLB_TURN` | `[[1,0,0],[0,0,-1],[0,1,0]]` | `place.py` | canonical z up to glTF y up |
| `P3D_TO_CV` | (−1, −1, 1) | `place.py` | PyTorch3D axes to OpenCV axes |
| `MIN_AREA` | 0.01 | `views.py` | smaller masks are `small` |
| `MIN_CONSISTENCY` | 0.5 | `views.py` | lower is `inconsistent` |
| `MIN_SPACING_DEG` | 15° | `views.py` | closest pair with a free pick |
| `MAX_GAP_DEG` | 120° | `views.py` | wider camera gap turns the long-object rule off |
| `LONG_FOOTPRINT` | 1.2 | `views.py` | footprint ratio of a long object |
| `FACE_ON_DEG` | 25° | `views.py` | face-on view |
| `MIN_CORNER_VIEWS` | 4 | `views.py` | views that must remain after the long-object rule |
| consistency mask growth | 2% of the image diagonal | `views.consistency` | grown masks |
| consistency budget | 100,000 points | `views.consistency` | thinning |
| truncation border | 2 px | `views.truncated` | mask touches the border |
| quality area | full at 5% of the image | `views.quality` | area term |
| quality sharpness | full at `rel` 0.9 | `views.quality` | sharp term |
| quality clipping | 0.5 above 2% of mask pixels clipped | `views.quality` | clipped term |
| inconsistent share | more than a third fails | `views.select` | auto mode exit code 2 |
| spacing floor | 3 views | `views.thin` | k-center with one fewer stops here |
| k-center swap gain | 1° | `views.kcenter` | radius drop for a swap |
| footprint | angles 0 to 89, percentiles 1 and 99, about 20,000 points | `views.footprint` | smallest rectangle |
| `MIN_IOU` | 0.5 | `steps.py` | agent skipped below this mean mask IoU |
| `REVIEW_AFTER` | `select` | `steps.py` | review pause |

## Commands

| Command | Runs in | What it does |
|---|---|---|
| `python -m harpor.webapp.video topics --job J` | `envs/web` | lists a bag's camera topics into `frames/topics.json` with previews |
| `python -m harpor.webapp.video analyze --job J` | `envs/web` | probes and decodes the input, writes `meta.json`, thumbnails, preview, `stamps.json` |
| `python -m harpor.webapp.video extract --job J` | `envs/web` | writes the pool frames, `pool.json` and `undistort.json` |
| `python -m harpor.stage_a.sam3_masks --scene DIR --prompt NOUN [--pick NAME=K ...]` | `envs/sam3seg` | SAM 3 masks of every photo |
| `python -m harpor.stage_a.mvsam3d prep --scene DIR --mask-prompt NAME --out RUN [--max-side 1024]` | `envs/sam3d` | crops and resizes the views to one size |
| `envs/da3/bin/python -m harpor.stage_a.mvsam3d da3 --da3-root DIR --out RUN [--model M] [--process-res 504]` | `envs/da3` | Depth Anything 3 cameras, depth and pointmaps |
| `python -m harpor.stage_a.mvsam3d sam3d --mv-root DIR --sam3d-root DIR --out RUN [--seed 42]` | `envs/sam3d` | MV-SAM3D mesh, Gaussians and pose |
| `python -m harpor.stage_a.mvsam3d place --out RUN` | `envs/sam3d` | cameras, scale and pose fits, `posed.glb`, overlays, `placement.json` |
| `python -m harpor.webapp.views select --job J` | `envs/web` | chooses the views and builds `J/run` |

## Terms

| Term | Meaning |
|---|---|
| pool | the candidate frames plus the snapped manual picks, written by `extract` |
| pool name | `f<idx:05d>`, the name of a pool frame |
| candidate | the sharpest well-exposed frame of a time bin |
| snapped pick | a manual pick moved to the sharpest frame within 0.25 s |
| relative sharpness (`rel`) | Laplacian variance over the median of the frames within 0.5 s |
| header clock, log clock | frame times from `header.stamp` or from the recorder's log time |
| stamp warning | a header stamp that is zero, goes back or repeats |
| black frame | the stand-in for an undecodable bag message |
| rectified topic | a topic named with `rect`, or with all-zero distortion in its camera_info |
| camera_info topic | the image topic without its image segments, plus `camera_info` |
| typestore | the message definitions rosbags decodes with: ROS 2 Humble plus Livox |
| edit-list trap | Stray's `rgb.mp4` hides frame 0 behind its edit list |
| upright turn k | counterclockwise quarter turns from gravity for a Stray capture |
| upright agreement | share of voting frames whose own up gives k |
| preview stride | step between frames kept in `preview.mp4` |
| slug | the prompt in lower case with `_` for other characters |
| instance | one object that SAM 3 finds for the prompt in a photo |
| natural order | digit-only names by number first, then the others alphabetically |
| used view | a masked pool view that the user did not exclude |
| quality q | product of the score, area, truncated, sharp and clipped terms |
| consistency | the smaller of the into and out shares of reprojected masked points |
| object center | median of the confident masked DA3 points of the consistent views |
| view direction | unit vector from the object center to a camera center |
| coverage radius | largest angle from a usable view to its nearest pick |
| face-on view | a view within 25° of a side normal of a long object |
| truncated view | a view whose mask touches the 2 px image border |
| anchor, view 0 | the first view of the run; its camera frame is W |
| frame W | the OpenCV camera frame of view 0, in DA3 units or LiDAR meters |
| pool folder, run folder | `J/pool` with all masked views, `J/run` with the chosen views |
| canonical frame | SAM 3D's object frame, z up, stored y up in the GLB |
| `da3_output.npz` | depth, conf (N, h, w); pointmaps (N, h, w, 3); pointmaps_sam3d (N, 3, h, w); extrinsics (N, 3, 4); intrinsics (N, 3, 3); image_files; process_res |
| mean IoU | mean over the views of the silhouette and mask intersection over union |

## README and code differences

- README note 1 (README.md:239) says that MV-SAM3D's `params.npz` gives the pose. HARPOR writes the pose to `run/pose.json` and never writes or reads `params.npz` (harpor/stage_a/mvsam3d.py:195-200, 424).
- README note 4 (README.md:383-384) names `runs/mvsam3d_example/cmd.sh` and `STEPS="sam3d place"`. The working tree has no `runs/` folder.
- README note 8, Flow step 4 (README.md:1183-1184), says that SAM 3 masks every candidate and that prep and DA3 run on all candidates. The code masks every pool frame, which in manual mode also holds the snapped picks (harpor/webapp/video.py:500, harpor/webapp/steps.py:244).
- README note 4 (README.md:423-424) says that select leaves frames that cut a long object off out of the selection. The code leaves truncated views out only when at least one used view is face-on, not for every long footprint (harpor/webapp/views.py:469, 495).
- README note 8, Flow step 4 (README.md:1189), says that select keeps the picks at least 15 degrees apart. Two fixed views (view 0 and locked views) can stay closer, with the warning `two picks are only X deg apart` (harpor/webapp/views.py:211-223, 509-510).
- Module docstring, not README: video.py:15-17 lists `topics.json` without `lidar`, `lidar_skipped`, `tf` and without the topic keys `frame_id`, `camera_axes`, `camera_axes_from`, `tf_links`. `rosbag.image_topics` writes them all (harpor/webapp/rosbag.py:390-399).
- Module docstring, not README: rosbag.py:15-16 says that the namespace drops trailing `image`, `image_raw`, `image_rect` or `compressed` segments. `IMAGE_SEGMENTS` also drops `image_color`, `image_mono`, `image_rect_color` and `image_rect_mono` (harpor/webapp/rosbag.py:49-50).
- README note 4 (README.md:391-392) says that `cameras()` scales K from DA3's 504 px. The code scales from the shape of the DA3 depth array, whatever size DA3 returns for `--process-res` (harpor/stage_a/mvsam3d.py:212-221). This is a precision, not a conflict.

## Open questions

- What DA3's `process_res` of 504 means (long side, short side or another rule) and which processed size (h, w) DA3 returns. That logic is in the Depth-Anything-3 clone, not in this repo.
- The unit of the DA3 output. The mvsam3d docstring says meters for the Nested model, which HARPOR code cannot confirm.
- Whether any consumer outside HARPOR uses `run/splat.ply`. No HARPOR code reads it.
- Whether MV-SAM3D returns one or three scale values. `canonical_glb_to_w` accepts both.
- README note 3 says that the texture bake renders 100 views of the Gaussians. That number lies in SAM 3D's code and is not verified here.
- The Stray Scanner device facts (HEVC video, 1920 × 1440 px, 256 × 192 depth) come from README note 9. The code only enforces the 2^20 pixel limit on depth images.
- How MV-SAM3D's `load_images_and_masks_from_path` reads the mask from the alpha channel of `input/object/<name>.png`. That loader is in the MV-SAM3D clone.
- Which warnings the browser page shows for HDR video and raw distorted topics (agent K's scope).
