# Facts of agent D: Metric scale from LiDAR

## Files

| Path | Written by | Read by | Content |
|---|---|---|---|
| J/pool/lidar.json | `lidar.scale` (stage `lidar`), last; `lidar.geometry` | `steps.done`, `steps.guard`, `views.metric_scale`, server (`lidar_compact`, `lidar_stale`, `scale_failed`), `agent_step.geometry_request`, `jobs.package` | the scale record: version, ok, s, reason, source, extrinsic, intrinsics, time, views, combine, da3, warnings, seconds, geometry |
| J/lidar/check/<view>.jpg | `lidar_scale.check_image` (from `estimate`) | server (review page, ALLOW) | prep image dimmed, long side 640 px, mask outline, points colored by r over s |
| J/lidar/cloud/<view>.glb | `lidar.write_clouds` | `views.build_run` (copy), server only while lidar.json ok false | GLB nodes scan, used, diff (+ `_DIFF`, extras), da3 (bag only), glTF axes |
| J/lidar/samples.npz | `lidar.cache_write` | `lidar.cache_read` | one float32 (N, 3) array [u, v, z] per extracted frame, named f00012 |
| J/lidar/clouds.npz | `lidar.cache_write` | `lidar.cache_read` | `<frame>_xyz` (camera points row for row with samples), `<frame>_scan`, float32 (M, 3), meters |
| J/lidar/samples.json | `lidar.cache_write` (after the NPZ files) | `lidar.cache_read` | key, frames, clouds, info (source, extrinsic, intrinsics, time, frames, rays, warnings), points |
| J/lidar/geometry/<view>.npz | `lidar.write_geometry` | `views.copy_geometry` | xyz (float64, camera m), origin, pixel (prepared image), row (int64), flags (uint16) |
| J/lidar/geometry/index.json | `lidar.write_geometry` (after every NPZ) | `views.copy_geometry`, `agent_step.geometry_request` | version 1, kind, profile, sensor, capture, prep_sha256, crops, views |
| J/lidar/calibration/<name> | server `set_calibration` | `lidar.calibration` | the uploaded calibration bytes (YAML or JSON, at most 64 KB) |
| J/job.json "calibration" | server `set_calibration`, `delete_calibration`, `Runner.submit_analyze` (deletes on a camera topic change) | `steps.done`, `lidar.calibration`, `jobs.lidar_settings`, `video.undistortion` | {name, bytes, sha256, lidar_topic} plus read_calibration's fields |
| J/job.json "lidar" | `jobs.create_job` (stray on), `Runner.submit_build` via `lidar_settings` | `steps.lidar`, `steps.skip`, `steps.done` | null, {"kind": "rosbag", "topic": T} or {"kind": "stray"} |
| J/frames/stamps.json | `video.analyze` (bag) | `lidar.camera_stamps` | topic, clock ("header" or "log"), header_ns, log_ns (index i = frame i) |
| J/frames/topics.json | stage `topics` (`rosbag.image_topics`) | `lidar.rosbag_samples`, `jobs.lidar_settings`, server `set_calibration` | lidar, lidar_skipped, topics (frame_id, camera_axes, camera_axes_from, tf_links), tf |
| J/frames/undistort.json | `video.extract` (`video.undistortion`) | `lidar.undistorted`, `steps.done("extract")` | version 1, K (pinhole), size, source {K, D, model, size}, calibration_sha256, covered |
| J/run/da3_output.npz | `views.build_run` | sam3d, place and later stages | picks' DA3 arrays, depth, pointmaps, pointmaps_sam3d and translations times s, metric_scale |
| J/run/prep.json | `views.build_run` | later stages, `agent_step.geometry_request` | "metric_scale": s or null |
| J/selection.json | `views.select` | server, `agent_step.geometry_request` | "metric_scale": {s, views_used, spread_rel} or null |
| J/run/lidar/<i>.glb | `views.build_run` (only with a scale) | server (Inputs tab) | copy of the pick's J/lidar/cloud/<name>.glb |
| J/run/lidar/geometry/<i>.npz | `views.copy_geometry` | agent stage (`harpor.agent.lidar_geometry`) | copy of the pick's pool NPZ, unscaled |
| J/run/lidar/geometry/index.json | `views.copy_geometry` | `agent_step.geometry_request`, agent stage | version, kind, profile, pool_index_sha256, metric_scale, views (pool entry + index, pool_name, file, pool_file) |
| J/run/placement.json | `mvsam3d.place` | later stages | metric_scale and units text |
| J/video/stray/export/ | `stray.unpack` (frames stage, again by the lidar stage) | `lidar.stray_samples` | depth/, confidence/, odometry.csv, camera_matrix.csv, rgb.mp4, imu.csv |
| J/video/stray/.unpacked.json | `stray.unpack` (last) | `stray.unpack` | bytes, mtime_ns, root, members |
| J/results.zip (lidar.json) | `jobs.package` | user | copy of J/pool/lidar.json |
| J/logs/lidar.log | job runner (stage stdout and stderr) | server SSE, `jobs._last_line` | PROGRESS lines, summary lines, warnings, the reason |

## Private files and folders

| Path | Mode | Content |
|---|---|---|
| J/lidar/ | 0700 (server chmod; `cache_write` mkdir mode) | the LiDAR outputs and the calibration |
| J/lidar/calibration/ | 0700 | the one uploaded calibration file |
| J/lidar/calibration/<name> | 0600 (O_EXCL temp file, then os.replace) | the calibration bytes |
| J/lidar/geometry/ | 0700 (mkdir mode) | measured returns per pool view |
| J/lidar/cloud/ | 0700 (mkdir mode) | the clouds of the Inputs tab |

## Constants

| Name | Value | File | Meaning |
|---|---|---|---|
| `VERSIONS` | {"rosbag": 3, "stray": 2} | harpor/stage_a/lidar_scale.py | pool/lidar.json version per source kind; steps.done needs it |
| `SCALED` | depth, pointmaps, pointmaps_sam3d | lidar_scale.py | arrays that apply_scale multiplies (and the extrinsics' translation) |
| `MIN_Z` | 0.1 m | lidar_scale.py | nearer points are dropped by project |
| `FOLD_MARGIN` | 0.2 | lidar_scale.py | pinhole pre-filter grows the image by this share per side |
| `FOLD_STEPS` | 4096 | lidar_scale.py | intervals of the distortion curve in fold_limit |
| `UNPROJECT_STEPS` | 200 | lidar_scale.py | most iterations of unproject |
| `UNPROJECT_TOL_PX` | 0.01 px | lidar_scale.py | reprojection tolerance of unproject |
| `DISTORTION_MODELS` | plumb_bob, rational_polynomial, equidistant | lidar_scale.py | supported models |
| `MODEL_ALIASES` | radtan, radial-tangential → plumb_bob; fisheye, kannala_brandt, kannala-brandt → equidistant | lidar_scale.py | model name aliases |
| `ZBUFFER_TOL` | 0.03 | lidar_scale.py | relative z-buffer tolerance |
| `ZBUFFER_ABS` | 0.09 m | lidar_scale.py | absolute z-buffer tolerance (3 sigma of range noise) |
| `ERODE_FRAC` | 0.01 | lidar_scale.py | mask erosion as a share of the DA3 grid diagonal (at least 1 px) |
| `ERODE_KEEP` | 0.3 | lidar_scale.py | erosion shrinks while the eroded mask keeps less than this share |
| `CONF_PERCENTILE` | 30 | lidar_scale.py | DA3 conf must reach this percentile of conf in the whole mask |
| `MIN_POINTS` | 30 | lidar_scale.py | fewer valid points: few_points |
| `MAX_IQR_REL` | 0.25 | lidar_scale.py | wider IQR of used r over s_i: scattered |
| `TRIM_MADS` | 3.0 | lidar_scale.py | trim width in normal MADs (1.4826 MAD) |
| `TRIM_MIN_REL` | 0.02 | lidar_scale.py | smallest trim half width: ln 1.02 (log) or 2% of the median (linear) |
| `MAX_TRIM_REL` | 0.4 | lidar_scale.py | trim drops more of the valid points: scattered |
| `MAX_TRIM_NEAR_REL` | 0.1 | lidar_scale.py | trim drops more below the median r: scattered |
| `RAY_SPAN` | 0.25 | lidar_scale.py | ray traced from range/1.25 to range/0.75 |
| `RAY_STEP_PX` | 0.5 px | lidar_scale.py | mean DA3 px per ray step |
| `RAY_STEPS` | (64, 512) | lidar_scale.py | least and most steps per ray |
| `RAY_EDGE_DEG` | 84.0 deg | lidar_scale.py | depth change faster than such a slanted surface is an edge |
| `RAY_EDGE_REL` | 0.005 | lidar_scale.py | plus this share of the depth (DA3 noise) |
| `RAY_FIT_PX` | 3.0 px | lidar_scale.py | line fit width around the first crossing |
| `RAY_MAX_FRONT` | 0.1 | lidar_scale.py | larger front_rel: scattered |
| `RAY_PASSES` | 3 | lidar_scale.py | most passes of follow_rays |
| `RAY_TOL` | 1e-4 | lidar_scale.py | passes stop when s_i changes less (not in thresholds()) |
| `RAY_CHUNK` | 250,000 | lidar_scale.py | ray samples per chunk (487 rays of 513 samples) |
| `WEIGHT_CAP` | 2000 | lidar_scale.py | view weight sqrt(min(points_used, 2000)), capped at the median weight |
| `OUTLIER_MADS` | 3.0 | lidar_scale.py | outlier cut in normal MADs |
| `OUTLIER_MIN_REL` | 0.05 | lidar_scale.py | smallest outlier cut ln 1.05 |
| `MIN_VIEWS` | 3 | lidar_scale.py | least views with points and used views |
| `MAX_SPREAD_REL` | 0.08 | lidar_scale.py | largest spread_rel |
| `S_MIN`, `S_MAX` | 0.5, 2.0 | lidar_scale.py | accepted range of s |
| `CAUSES` | per kind: coverage, agreement, spread, range | lidar_scale.py | cause texts of failed checks |
| `CHECK_SIDE` | 640 px | lidar_scale.py | long side of check images |
| `CHECK_RANGE` | 1.25 | lidar_scale.py | colors saturate at r/s 0.8 and 1.25 |
| `ORTHONORMAL_TOL` | 1e-3 | lidar_scale.py | calibration rotation tolerance; also rosbag.rotation |
| `MAX_TRANSLATION` | 2.0 m | lidar_scale.py | longer calibration translation: "is it in millimeters?" |
| `MAX_YAML_DEPTH` | 16 | lidar_scale.py | deepest YAML nesting of a calibration |
| `R_OPT_LINK` | [[0,-1,0],[0,0,-1],[1,0,0]] | lidar_scale.py | optical axes from body axes |
| `WINDOW_S`, `WINDOW_MAX_S` | 0.05 s, 0.1 s | harpor/webapp/lidar.py | point window half width bounds (half the scan period between) |
| `READ_S` | 0.4 s | lidar.py | least read span; also the TF gap warning limit |
| `CLOCK_TOL_S` | 0.2 s | lidar.py | clock agreement tolerance; part of the read span |
| `CACHE_VERSIONS` | {"rosbag": 8, "stray": 7} | lidar.py | samples cache key versions |
| `SCAN_POINTS` | 60,000 | lidar.py | most points of a view's scan in its cloud |
| `SCAN_KEEP` | 20,000 | lidar.py | random subset kept per scan while reading |
| `DA3_POINTS` | 60,000 | lidar.py | most DA3 surface points in a cloud |
| `GEOMETRY_VERSION` | 1 | lidar.py | version of J/lidar/geometry (= lidar_geometry.VERSION) |
| flags | IN_MASK 1, BOUNDARY 2, MIXED 4, CONF_MISSING 8, CONF_LOW 16, EXCLUDED 32, OFFSET 64, HIDDEN 128 | lidar.py | bits of the returns' flags |
| `EDGE_FRAC` | 0.01 | lidar.py | BOUNDARY band as a share of the prepared image diagonal (at least 1 px) |
| `LIDAR` | PointCloud2 and CustomMsg of livox_ros_driver, livox_ros_driver2, livox_interfaces | harpor/webapp/rosbag.py | LiDAR message types |
| `TF` | tf2_msgs/msg/TFMessage, tf/msg/tfMessage | rosbag.py | TF message types |
| `AXES_TOL_DEG` | 20 deg | rosbag.py | tolerance of the camera axes rule from TF |
| `RATE_MESSAGES` | 11 | rosbag.py | messages that time a LiDAR topic's rate |
| `POINT_TIME_S` | 0.5 s | rosbag.py | per-point times further from the stamp are not used; caps the read span period |
| `TIMEBASE_S` | 0.2 s | rosbag.py | Livox timebase further from the header stamp is on another clock |
| `MIN_FOCAL` | 0.1 | rosbag.py | fx or fy below this share of the long side is a placeholder |
| `ASPECT_TOL` | 0.01 | rosbag.py | intrinsics scale to another size when aspect ratios agree this well |
| `POINT_TIMES` | t (uint32 ns), time (float32 s), timestamp (float64 abs) | rosbag.py | PointCloud2 time fields in order |
| `LIVOX_TAGS` | 0x00, 0x10 | rosbag.py | kept values of tag & 0x30 |
| `MIN_CONF` | 2 | harpor/webapp/stray.py | ARKit high confidence |
| `Z_RANGE` | (0.1, 5.0) m | stray.py | kept depth range of samples |
| `DEPTH_UNITS` | 1000.0 | stray.py | depth PNGs hold millimeters |
| `MAX_DEPTH_PIXELS` | 2^20 | stray.py | larger depth or confidence images are refused before decoding |
| `MAX_CAMERA_MATRIX` | 4096 bytes | stray.py | larger camera_matrix.csv is ignored |
| `MAX_CALIBRATION` | 64 KB | harpor/webapp/server.py | largest calibration upload (413) |
| `CALIBRATION_SUFFIXES` | .yaml, .yml, .json | server.py | accepted calibration suffixes (415) |
| `LIDAR_COUNTS` | views, views_with_points, views_used, outliers, scattered, few_points, no_mask, no_samples | server.py | counts in lidar_compact |
| `UNDISTORT_VERSION` | 1 | harpor/webapp/steps.py | version of frames/undistort.json |

## Commands

| Command | Runs in | What it does |
|---|---|---|
| `python -m harpor.webapp.lidar scale --job J` | envs/web, CPU, server host, from the repo root (stage `lidar`, started by the job runner) | samples, estimate, check images, clouds, measured returns, then pool/lidar.json; exit 1 when not ok |
| `python -m harpor.webapp.lidar geometry --job J` | envs/web, by hand | keeps the measured returns of an older job; scale unchanged, records s_kept and s_now; copies the run's picks |

## Terms

| Term | Meaning |
|---|---|
| metric scale s | one factor that brings DA3's depth, point maps and camera translations to meters; applied in select |
| sample | one row [u, v, z]: pixel of the upright full-size frame (centers at integers) and depth in m along the optical axis |
| read span | half width of a frame's log-time read window: max(0.4 s, window + period + 0.2 s), period capped at 0.5 s |
| point window | ±half the scan period, 50 to 100 ms, around the camera stamp, for per-point times |
| time base | "header" (header stamps, plus time_offset_s) or "log" (recorder log times) for matching frames and scans |
| last point | the latest point time of a scan, ignoring one bad time beyond 2 x p99 − p1 |
| T_cam_lidar | 4x4 that maps LiDAR points into the camera's optical axes (x right, y down, z forward) |
| camera_axes_from | rule that decided the camera frame's axes: name, tf, default, or calibration |
| fold limit | where the distortion curve stops increasing; points beyond it are dropped |
| z-buffer | keeps points with z ≤ 1.03 x the nearest z in the 3x3 DA3 neighborhood + 0.09 m |
| trim | keeps ratios within max(3 x 1.4826 MAD, 2%) of the median (ln r, or r along rays) |
| view status | no_mask, no_samples, few_points, scattered, candidate, then used or outlier after combine |
| ray hit | where a LiDAR ray first meets s x DA3's depth without crossing an edge |
| twin | a point mirrored about its ray crossing; a hit stays only when its twin lands on DA3's grid |
| front_rel | share of eroded-mask rays (z-buffer kept) that stay in front of the surface over their span |
| lock | a view whose s is another surface's (a wall behind the object); front_rel catches it |
| passes | number of follow_rays passes, each from the previous s_i (at most 3) |
| spread_rel | exp(weighted RMS of used ln s_i about ln s) − 1 |
| check image | lidar/check/<view>.jpg with points colored by r over s |
| measured returns | per-view LiDAR endpoints kept for the agent's geometry check (J/lidar/geometry) |
| profile | "livox" for a Livox sensor, else null; picks the agent's calibrated profile |
| k (turns) | counterclockwise quarter turns that make a Stray capture's frames upright |

## README and code differences

- README note 9, Rosbag source 9 (README.md:1671) says the bag cache key version is `CACHE_VERSIONS["rosbag"]` 7. The code has 8 (harpor/webapp/lidar.py:60). README.md:2072 says "cache versions 8 and 7", which matches the code.
- README.md:1679 says "A Stray capture's key stays at version 6", and README.md:1744 says `CACHE_VERSIONS["stray"]` 6. The code has 7 (lidar.py:60).
- README note 9 "Steps" (README.md:2076-2079) lists only `python -m harpor.webapp.lidar scale`. The code also has the subcommand `geometry --job J` (lidar.py:1148-1179, 1187-1190), which keeps the returns of an older job without a new scale.
- README "Measured returns" (README.md:2073-2074) says that rerunning the lidar and select stages upgrades an older job. The code also offers `lidar geometry --job J`, which upgrades without changing the scale (lidar.py:1148).
- README.md:2005-2007 says that `lidar_scale.estimate` gives the version of the estimator that ran, so a scale without rays never counts as a bag's current one. The stage's record takes the version from the job's kind (`lidar.record`, lidar.py:1066) and ignores the estimate's version. Both agree because the stage always passes rays for a bag (lidar.py:1118-1121).
- README failure table (README.md:1948) says coverage fails when fewer than 3 views have at least 30 valid points. The code counts `candidate` and `scattered` views (lidar_scale.py:679). A view scattered by the free-space rule can have fewer than 30 valid points (lidar_scale.py:624-628).

## Open questions

- `info.frames[n].scans` (lidar.py:673-674) compares each scan's log time with `t_cam`, which is in the header clock (plus the offset) in the header base. With a nonzero `time_offset_s`, or a LiDAR on its own clock, the list can come out empty or name other scans. The comment says "by stamp". Whether the log time is intended is unclear. The agent's geometry split reads this list (two frames that share a scan are one viewpoint).
- The task brief lists LaserScan among the decoders. The code has no LaserScan support anywhere (`rosbag.LIDAR` has only PointCloud2 and Livox CustomMsg). Such topics appear in neither `lidar` nor `lidar_skipped`.
- The `geometry` command does not catch `Failed` from the source (lidar.py:1163), so a source failure there ends with a traceback, not a plain reason.
- `CONF_LOW` (16) is defined (lidar.py:937) but `write_geometry` never sets it. Whether the agent side expects it is not visible in my scope.
- The code does not say what the Livox tag bits 0x00 and 0x10 of `tag & 0x30` mean (which returns they are).
- The README's synthetic accuracy numbers (for example +0.78% without rays, +0.03% with rays) come from tests and runs that I could not run. Real DA3 noise on the user's frames is unmeasured, according to the README.
