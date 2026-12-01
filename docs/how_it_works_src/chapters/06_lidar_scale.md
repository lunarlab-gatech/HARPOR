# Metric scale from LiDAR

This chapter describes the `lidar` stage of the web app and the estimator behind it. The stage measures one metric
scale factor s for a job. It compares Light Detection and Ranging (LiDAR) depth with the depth of Depth Anything 3
(DA3). The `select` stage then multiplies DA3's depth, point maps and camera translations by s. The stage also keeps
the measured LiDAR returns for the agent's geometry check.

The code lives in four files. `harpor/stage_a/lidar_scale.py` holds the estimator, the camera model, the calibration
reader and the undistortion maps. `harpor/webapp/lidar.py` holds the stage itself: the samples of each source, the
cache, the clouds for the Inputs tab and the measured returns. `harpor/webapp/rosbag.py` decodes the LiDAR scans and
the transform tree of a Robot Operating System (ROS) bag. `harpor/webapp/stray.py` reads the depth images of a Stray
Scanner capture.

## Why the scale is needed

The size of the reconstruction comes from DA3 Nested (`depth-anything/DA3NESTED-GIANT-LARGE-1.1`). DA3 Nested
estimates metric depth, but it does not measure it. The physical properties depend strongly on the size. The README notes that the masses of the VoMP material model grow with the size cubed. The inertias grow with the size to the fifth power. A size error of 5% therefore gives a mass error of about 16% and an inertia error of about 28%.

The README and `results/ice_runs.md` report a test on the cluster, called phase 0. That test ran the multi-view Segment Anything 3D reconstruction (MV-SAM3D) and the `place` step on a chair run. The test scaled DA3's output by 1, 1.25 and 2. MV-SAM3D was exactly scale-equivariant. At s = 2, the pose translation and scale ratios were both 2.0000.

The `place` step has no thresholds that depend on units, but its mask fit has a flat optimum. That fit limits the final
metric size to a few percent, and the LiDAR scale does not.

A job can therefore take an optional LiDAR. The LiDAR gives one factor s, and every stage after `select` then works in
meters. A job without LiDAR runs as before. Its `lidar` stage shows as skipped with the note "turned off: no LiDAR".

## Where the scale enters the pipeline

The `lidar` stage runs between `da3` and `select` (see the chapter "The web app server, the job runner and the command
line"). The stage runs on every pool view, not only on the picks. More views give a better estimate, and the review
page shows the scale before Build. The stage writes `J/pool/lidar.json` and leaves `J/pool/da3_output.npz` raw.

The `select` stage reads the record through `views.metric_scale`. That function returns None for a job without LiDAR.
For a job with LiDAR, the function stops `select` before it removes any output, with one of these reasons:

- "LiDAR is on but pool/lidar.json is missing; run the metric scale (LiDAR) stage first".
- "pool/lidar.json is not valid JSON; run the metric scale (LiDAR) stage again".
- "pool/lidar.json is not a LiDAR record; run the metric scale (LiDAR) stage again", for a file without a JSON object.
- "the LiDAR metric scale failed: <reason>. Fix it and retry, or build again with LiDAR off", when `ok` is not true.
- "pool/lidar.json has no usable scale (<s>); ...", when s is not a finite positive number.

Then `views.build_run` copies the picks into `J/run` and slices DA3's arrays to them. With a scale, `build_run` passes
the sliced arrays through `lidar_scale.apply_scale`. That function returns a copy, so the raw pool stays unchanged.

| Array of `run/da3_output.npz` | With a LiDAR scale s |
|---|---|
| `depth`, `pointmaps`, `pointmaps_sam3d` | multiplied by s, with the same data type |
| `extrinsics` | the translation column multiplied by s, the rotations unchanged |
| `metric_scale` | a new key: s times any earlier `metric_scale` (1.0 by default) |
| `intrinsics`, `conf`, `image_files`, `process_res` | unchanged |

`apply_scale` raises "the scale is a positive number, not <s>" for a scale that is zero, negative or not finite.
`build_run` rebuilds `J/run` from the raw pool on every run, so s enters exactly once. `run/prep.json` "metric_scale"
holds the number s, and `selection.json` "metric_scale" holds `{s, views_used, spread_rel}`. Without LiDAR both keys
are null, and the NumPy archive (NPZ) `run/da3_output.npz` has no `metric_scale` key. `select` prints "metric scale <s>
from LiDAR applied".

With a scale, `build_run` also copies each pick's LiDAR cloud and measured returns into `J/run/lidar/`. Later sections
describe those files. The `place` step writes `metric_scale` and `units` into `run/placement.json`. The units read
"meters (LiDAR scale applied in select)" or "DA3 units (meters)". The `sam3d` step ends the "frame" text of
`run/pose.json` with the same units (see the chapter "Stage A: masks, views, depth, MV-SAM3D and placement").

This place for the scale is safe for three reasons:

- Every later stage reads `run/da3_output.npz`: MV-SAM3D's input, `cameras.json`, the checks of `place` and the up hint
  of `align`.
- The `lidar` stage comes before `select`, so no build can skip a missing or stale scale. Build from review resumes at
  `sam3d`, but `Runner.resume` starts from `lidar` when that stage is not done.
- MV-SAM3D is scale-equivariant, so one factor for the whole run scales its output exactly.

## How the stage starts

The job runner starts the stage as one subprocess. `steps.command("lidar", ...)` builds this script:

```
set -eo pipefail
G=<HARPOR_ROOT>
J=<runs folder>/<job id>
C=<repo>
cd $C && $G/envs/web/bin/python -m harpor.webapp.lidar scale --job "$J"
```

The stage runs in `envs/web` on the CPU of the server's host, outside any container. It uses numpy, scipy, pillow and
rosbags. The runner sets `PYTHONUNBUFFERED=1`, so the `PROGRESS x` lines reach the stage log at once. The stage is not
in `steps.GPU`.

The module has two subcommands. Each takes one required flag, `--job J`, the job folder with `job.json`. Another
subcommand name fails with argparse's "invalid choice" message and exit code 2.

| Command | What it does |
|---|---|
| `python -m harpor.webapp.lidar scale --job J` | gathers the samples, runs the estimate, writes every output, exits 1 when the record is not ok |
| `python -m harpor.webapp.lidar geometry --job J` | keeps the measured returns of an older job and leaves its scale unchanged |

`job.json` "lidar" turns the stage on. `steps.lidar` accepts three forms: null, `{"kind": "rosbag", "topic": T}` with
a non-empty topic, and `{"kind": "stray"}`. Any other value raises ValueError. `jobs.create_job` gives a new Stray
Scanner job `{"kind": "stray"}`, so LiDAR is on by default for a capture. A video job and a new bag job start with
null. `steps.skip("lidar")` returns "turned off: no LiDAR" for a job without LiDAR.

`steps.done("lidar")` is true only when four conditions hold:

1. `pool/lidar.json` parses as a JSON object, and its `ok` is true.
2. `job.json` "lidar" "kind" is a kind of `lidar_scale.VERSIONS`.
3. The record's `version` equals `VERSIONS[kind]`: 3 for "rosbag" and 2 for "stray".
4. The record's `extrinsic.calibration_sha256` equals the `sha256` of `job.json` "calibration". Both are null without
   a calibration.

An upload or a delete of the calibration therefore makes the record stale. A record of an older estimator is stale
too. `steps.guard("lidar")` turns a record with `ok` false into the reason "LiDAR scale: <reason>". The runner then
fails the job with the error "lidar: LiDAR scale: <reason>".

`lidar.scale()` runs these steps in order:

1. The function reads `job.json`. Without LiDAR it exits with "this job has no LiDAR (job.json lidar is null), so it
   has no metric scale stage".
2. The function lists the pool views (`mvsam3d.view_names`, the PNG names in `pool/input/images`). Without views or
   without `pool/da3_output.npz`, it exits with "the pool has no views with DA3 depth; run prep and da3 first".
3. The function prints `PROGRESS 0.000`. It removes `lidar/check/`, `lidar/cloud/`, `lidar/geometry/` and
   `pool/lidar.json`.
4. The function calls the source's sample function (`SOURCES[kind]`). A `Failed` error writes a record with `ok`
   false and exits with "no metric scale: <reason>".
5. The function prints `PROGRESS 0.900` and a summary of the source, the cache state, the extrinsic, the intrinsics
   and the time base.
6. The function runs `lidar_scale.estimate` on the pool views' samples, with the check images and, for a bag, the
   rays. A ValueError writes a failed record and exits.
7. The function writes the clouds of the Inputs tab, also when the record is not ok.
8. The function builds the record and writes the measured returns (`write_geometry`).
9. The function writes `pool/lidar.json` last. With `ok` true, that file is the stage's done marker.
10. The function prints one line per view and each warning as "warning: <text>". It exits with "no metric scale:
    <reason>" when the record is not ok. Otherwise it prints the result and `PROGRESS 1.000`.

Each view line reads "<name>: <status>, <used> of <points> points", plus ", s <s>, IQR <iqr>" when the view has a
scale. The result line reads "metric scale <s> from <n> views, spread <p>%". Steps 1 and 2 exit before the function
removes the old outputs. The runner clears `pool/lidar.json`, `lidar/check` and `lidar/cloud` itself before it reruns
the stage (`jobs.DERIVED`). The samples cache stays, because the stage tests its key.

A SystemExit with a text prints the text and ends the process with code 1. When `pool/lidar.json` then holds `ok`
false, the job error names its reason. Otherwise the error is "lidar: exit 1: <last line of the log>".

## The two sources

Both sources give the same samples. Every frame named like `f00012` gets an (N, 3) float array `[u, v, z]`. Here u
and v are pixels of the upright full-size frame `scene/images/<name>.png`, with pixel centers at integers. The value z is the depth in meters along the camera's optical axis. `SOURCES` maps the kind to its function, `rosbag_samples` or
`stray_samples`.

| Topic | Rosbag | Stray Scanner capture |
|---|---|---|
| Data | a LiDAR topic in the bag of the camera topic | the depth images of the iPhone export |
| Extrinsic | the bag's transform tree, or an uploaded calibration | none: the depth is aligned with the color camera |
| Intrinsics | calibration K, camera_info, or undistorted frames | none for the samples |
| Time matching | read windows, a time base and a point window | none: paired by frame number |
| Rays | the LiDAR's origin in each frame | none |
| Record version | 3 | 2 |

Both functions sample every frame that `extract` wrote, not only the pool views (`lidar.frame_names`). The function
reads `frames/pool.json` "names" and keeps the names whose PNG exists in `scene/images`. A later mask change can then
bring a frame into the pool without a new read of the input. The name of each pool view must be `f` plus digits. Another name fails with "pool views <names> are not named like f00012 (a frame number), so they are not frames of the input".

## Rosbag source

### Choosing the LiDAR topic

The `topics` stage lists the bag in `frames/topics.json` (see the chapter "Inputs: video, rosbag and Stray Scanner").
`rosbag.lidar_topics` adds the LiDAR topics, from the first message of each. A topic counts as LiDAR when its message
type is in `rosbag.LIDAR`. Those types are `sensor_msgs/msg/PointCloud2` and the Livox `CustomMsg` of
`livox_ros_driver`, `livox_ros_driver2` and `livox_interfaces`. The code has no decoder for `sensor_msgs/LaserScan`. A
LaserScan topic therefore appears in neither list.

For each LiDAR topic, the listing reads the first 11 messages (`RATE_MESSAGES`) and decodes only the first one. Each
entry of "lidar" holds these keys:

| Key | Content |
|---|---|
| `topic`, `type`, `msgtype` | the topic, "PointCloud2" or "CustomMsg", and the full message type |
| `frame_id` | the first scan's frame, without a leading "/" |
| `points` | the number of usable points in the first scan |
| `fields` | the PointCloud2 field names, or the 7 Livox point fields |
| `point_time` | true when the decoder found per-point times |
| `count`, `rate_hz` | the message count, and the rate from the log times of the first 11 messages |

A topic without messages goes under "lidar_skipped" with "no messages". A PointCloud2 without float x, y and z goes
there with "no float x, y and z fields (fields: ...)". A first message that the decoder cannot read goes there with
"cannot decode: <error>". LiDAR problems never fail the listing. The list sorts the LiDAR topics by message count,
highest first.

The user picks the LiDAR topic on the page (see the chapter "The browser interface and the demo gallery"). Start
sends it as `{"topic": T}`, and `jobs.lidar_settings` tests it before any GPU stage runs. The stage repeats the topic
tests, because a retry skips Start:

- The job's input must be a rosbag: "LiDAR of kind rosbag needs a rosbag input; this job's input is <kind>".
- The job must have a camera topic: "choose the bag's camera topic first".
- The bag must be on the server: "the uploaded bag <name> is not on the server; upload it again".
- The topic must be in "lidar". A skipped topic fails with "the LiDAR topic <T> cannot be used: <why>". Another topic
  fails with "<T> is not a LiDAR topic of the bag".

### Message types and decoders

`rosbag.typestore()` builds the ROS 2 Humble type store once and adds the Livox `CustomMsg` and `CustomPoint` types of
the three Livox packages. A bag without its own message definitions decodes with that store. `open_bag` also calls
`add_types`, which registers the types that a bag uses but does not define. A SQLite bag that defines Image but not
Livox therefore still decodes Livox.

#### PointCloud2

`decode_pointcloud2` returns `(xyz float32 (N, 3), t_ns int64 (N,) or None, header_ns, frame_id)`. The layout comes
from the fields' offsets, `point_step`, `row_step`, `height` and `is_bigendian`. The decoder takes the first field of
each name. The x, y and z fields must be float32 or float64, with a count of at most 1. The decoder also reads the
time fields of the table when their data type matches.

| Field | Data type | Meaning |
|---|---|---|
| `t` | uint32 (datatype 6) | nanoseconds after the header stamp |
| `time` | float32 (datatype 7) | seconds after the header stamp |
| `timestamp` | float64 (datatype 8) | an absolute time, in seconds or in nanoseconds |

The decoder applies these layout rules:

- A field that does not fit in `point_step` raises "field <n> at offset <o> does not fit in a point of <step> bytes".
- A `row_step` shorter than a row counts as no padding when the cloud has one row, or when the data has no room for
  padding. Some converters leave `row_step` at 0.
- Data too short for the rows raises "a WxH cloud of <step>-byte points with row_step <r> does not fit in <n> bytes".
- The decoder fills a missing padding of the last row with zeros.
- A float64 value beyond the float32 range becomes infinite and drops out.
- The decoder drops points with a coordinate that is not finite, and points at (0, 0, 0).

`point_times` tries `t`, `time` and `timestamp` in that order. A field gives times when more than half of its points
lie within 0.5 s (`POINT_TIME_S`) of the header stamp. For `timestamp`, the function tries seconds first and then
nanoseconds. The decoder then drops the points whose time is not finite or lies farther than 0.5 s. One bad time therefore costs only its own point.

Without such a field, the scan has no per-point times. The 0.5 s limit covers one
sweep of a LiDAR of 2 Hz or more.

#### Livox CustomMsg

`decode_livox` reads each point's `offset_time`, x, y, z and `tag`. The decoder keeps a point when `tag & 0x30` is
0x00 or 0x10 (`LIVOX_TAGS`), its coordinates are finite, and it is not at the origin. A point's time is `timebase +
offset_time` in nanoseconds. Some drivers stamp the header with the ROS clock and leave `timebase` on the LiDAR's own
clock. When `timebase` lies more than 0.2 s (`TIMEBASE_S`) from a set header stamp, the time is the header stamp plus
`offset_time`. A Livox scan therefore always has per-point times.

#### Reading the scans

`rosbag.scans(path, topic, windows)` yields `(log_ns, header_ns, xyz, t_ns)` for the messages within log-time
windows, in log-time order. `merge_windows` sorts the windows, drops the empty ones and merges the overlapping ones.
Each merged window is one indexed read, so the rest of the bag stays unread. Each window excludes its stop time.

The reader skips a message that it cannot decode, with "warning: cannot decode the <topic> message at log time <t> ns (<error>);
it is skipped". The reader also skips a scan without points. `lidar_connections` raises "the bag has no topic <T>" or "<T> is
<type>, not a LiDAR topic (PointCloud2 or Livox CustomMsg)".

### Frame times and the read windows

#### The frames' stamps and the read span

The `frames` stage writes `frames/stamps.json` for a bag: `{topic, clock, header_ns, log_ns}`. Index i of each list is
frame i of the camera topic. `clock` is "header" when every header stamp is set and increases, else "log". When the file is missing or names another topic, the stage fails. The reason reads "frames/stamps.json is missing or for another topic; choose the camera topic again to analyze the bag again". A frame number at or past the message count fails with
"frames <names> are not messages of <camera>, which has <count>; ...".

The stage reads scans only near each frame's log time. `read_span(period)` gives the half width of each frame's read
window:

```
p = min(period, 0.5 s)
read_span = max(0.4 s, window(p) + p + 0.2 s)
```

The span holds the point window, one sweep and the 0.2 s (`CLOCK_TOL_S`) of extra delay that the clock test accepts.
A live recorder logs a scan once the scan is swept. A bag whose log times copy the header stamps logs a scan at its
stamp, which can be its first point. The span is 0.4 s at 10 Hz, 0.5 s at 5 Hz, 0.55 s at 4 Hz and 0.8 s at 2 Hz. A
period over 0.5 s counts as 0.5 s, so a wrong listed rate cannot make every read long.

The first read uses the listed period: `topics.json` "rate_hz", else 100 ms. Each frame gets the window from t − span
to t + span around its log time t. When the calibration gives a nonzero `time_offset_s`, the frame also gets a window
around t plus that offset. After the first read, the stage measures the scan period from the scans. The measured period can exceed 1.1 times the listed one and give a longer span. The stage then also reads the rest of the wider windows (`unread`).

The second read prints "reading <topic> within <span> s of the frames, for its scan period of <p> ms". When no scan lies in the windows, the stage fails. The reason reads "<topic> has no scans within <span> s of the frames' times; was the LiDAR recording during the camera's frames?".

#### Filtering while reading

`read_scans` wraps `rosbag.scans` and prints `PROGRESS` lines from 0.1 to 0.85 as the windows pass. A second read
prints from 0.85 to 0.9. For each scan, the function keeps three things:

- The points that land in the image of a frame whose windows hold the scan's log time (`in_view`). Frames that share
  one transform and one size share one projection. A 360 degree LiDAR therefore does not fill the memory.
- A random subset of all the scan's points, at most 20,000 (`SCAN_KEEP`), taken before the in-view filter. `at_most`
  seeds the choice with the log time and keeps the points in order. These subsets feed the clouds of the Inputs tab.
- The time of the scan's last point (`last_point`), also taken before the filter. The time is None without per-point
  times.

`last_point` returns the latest point time that lies no further past the 99th percentile than the 1st percentile lies
before it. For a normal sweep, this rule gives the latest time. One bad time far past the sweep drops out. The decoder keeps such a time when it lies within 0.5 s of the stamp. The log base then moves every point of the scan by the last point.

#### The time base

`time_base(stamps, frames, scans, offset_ns)` decides how the stage matches frames and scans. `offset_ns` is the
calibration's `time_offset_s`, or None when the file gives none. The base is "header" when three conditions hold:

1. The camera's header stamps are usable (`clock` "header").
2. Every scan has a nonzero header stamp.
3. The calibration gives `time_offset_s`, 0 included, or the two clocks agree.

The stage compares the clocks by how long after its stamp each sensor's messages reach the log. The camera's offset
is the median log time minus header stamp over the frames. The LiDAR has one or two offsets: log time minus header
stamp, and log time minus the last point when the points have times. The clocks agree when one LiDAR offset lies
within 0.2 s of the camera's offset. A driver that stamps the sweep's start, such as `livox_ros_driver2`, fits the
last-point offset. A bag whose log times copy the header stamps fits the header offset.

Without per-point times, a stamp at the sweep's start puts the LiDAR's offset up to one period later. A clock offset
looks the same. The log base is then the safe choice, because it takes such a scan at the middle of its sweep. In the
log base, the stage matches frames and scans by log time, the recorder's one clock. The log base never uses
`time_offset_s`.

With a given `time_offset_s`, the base stays "header", and the log times only test the offset. The calibration's
relation is t_lidar = t_cam + `time_offset_s`. The test accepts a LiDAR offset within 0.2 s of the camera's offset
minus the given offset. The test also accepts a LiDAR offset within 0.2 s of the camera's offset. That second reading fits a bag whose log times copy the header stamps.

| Case | Base | Warning starts with |
|---|---|---|
| camera stamps unusable | log | "the camera's header stamps are zero, go backwards or repeat" |
| a scan without a header stamp | log | "some scans have no header stamp" |
| offset given, neither reading fits | header | "time_offset_s is X s, but the log times put the LiDAR's header clock D s from the camera's" |
| nonzero offset, only the zero shift fits | header | "... within 0.2 s of the camera's ...; either the bag's log times copy the header stamps, or time_offset_s is wrong" |
| no offset, the clocks disagree | log | "the camera's and the LiDAR's header clocks differ by D s" |
| log base with an offset | log | "time_offset_s (X s) is not used" |

Each warning that names the clocks quotes the measured offsets, with the last-point offset when the scans have point
times. The fifth warning ends with "give time_offset_s in the calibration (0 when both use one clock)". The time
record holds `base`, `offset_ms`, `log_minus_header_ms` `{camera, lidar}` and `log_minus_last_point_ms`. `offset_ms` is
the offset that the stage adds to the camera stamps: the given offset in the header base, 0 in the log base.

#### The scan period and the point window

`scan_period` returns the period in nanoseconds and its source. "scans" is the median step between the scans read, in
the base's clock. Steps over 0.8 s (twice `READ_S`) lie between read windows and do not count. "rate_hz" is the
listing's rate, which comes from the bag's first messages only. "default" is 100 ms.

`window(period)` gives the half width of the point window: half the period, at least 50 ms (`WINDOW_S`) and at most
100 ms (`WINDOW_MAX_S`). A spinning LiDAR sweeps the camera's view once per period. A window of half a period on each
side therefore holds one sweep wherever the camera's stamp falls. The README reports that a fixed ±50 ms missed the
view in about 1 frame in 5 at 5 Hz (synthetic).

#### The points of a frame

Each frame uses only the scans read for its own windows. The frame's time `t_cam` is the camera's header stamp plus
the given offset in the header base, or its log time in the log base. `frame_points(scans, base, t_cam, period)` then
picks the points:

- With per-point times on every scan, the frame takes every point whose time lies within ±`window(period)` of
  `t_cam`. In the header base, the point keeps its own time. In the log base, the time moves to the log clock: log
  time plus point time minus last point.
- Without them, the frame takes every point of the nearest scan, when that scan lies within one period. The scan's
  time is its header stamp in the header base. In the log base, the time is its log time minus half a period, the
  middle of its sweep.

The log base uses the last point because a live recorder logs a scan once it is swept. Only the transport delay then
remains. The README notes that an older rule used the header stamp. `livox_ros_driver2` sets that stamp at the first
point, so every point landed one period late.

The stage records each frame's acquisition in the samples info. `t_ns` is `t_cam`, and `window_ns` is `t_cam` plus and
minus the point window. `scans` lists the log times of the frame's scans whose log time lies within one period of
`t_cam`. The measured returns copy this record for the agent's geometry check.

### The transform tree and the chain from the camera to the LiDAR

#### Reading the transforms

The ROS transform tree (TF) links the frames of the sensors. `rosbag.transforms(r, windows)` returns edges `(parent,
child, T_parent_child 4x4, static, t_ns)`. The function reads every `/tf_static` message and the `/tf` messages within
the given log-time windows. With windows None, it reads all of `/tf`. Namespaced topics such as `/robot/tf` count too,
and both TF message types count (`tf2_msgs/msg/TFMessage`, `tf/msg/tfMessage`).

T_parent_child maps child points into the parent frame. Frame names lose a leading "/". `t_ns` is the transform's
header stamp, else the log time. `transform_matrix` builds the 4x4 matrix from the quaternion and the translation. The
function leaves out a zero or non-finite quaternion, a non-finite translation and a link to its own frame. It skips a
message that it cannot decode, with a warning.

#### The shortest chain

`tf_chain(edges, target, source, t_ns)` returns `(T_target_source, frames, kind)` or None, with kind "static" or
"dynamic". The search is breadth-first over the frames and goes both ways along the edges. A step from a child to its
parent uses the inverted transform (`invert`). The function first tries the static edges alone. When they give no
path, it adds the dynamic edges.

A dynamic link takes its value nearest `t_ns`, or its earliest value without a time. A static value replaces a dynamic
value of the same link. A static link given twice uses its last value, as tf2 does. A camera and a LiDAR in one frame
need no TF: the chain is the identity, `[frame]`, with kind "static".

`camera_to_lidar(cam_frame, lidar_frame, edges, t_ns, axes)` calls `tf_chain` with the camera as the target. The result
maps LiDAR points into the camera frame. `T_cam_lidar` must go to the camera's optical axes: x right, y down, z
forward. A camera frame can have body axes instead: x forward, y left, z up. For such a frame, the function multiplies the matrix's first three rows by `R_OPT_LINK` on the left:

```
R_OPT_LINK = [[0, -1, 0],
              [0, 0, -1],
              [1, 0, 0]]   # optical axes from body axes
```

#### The camera's axes

`rosbag.camera_axes_from(frame_id, edges)` decides the axes of the camera's frame by three rules in order. The listing
and the record store the deciding rule as `camera_axes_from`.

1. "name": the frame's name contains "optical", so the frame has optical axes.
2. "tf": one of the frame's TF links, to its parent or to a child, is the standard body-to-optical rotation within 20°
   (`AXES_TOL_DEG`). A Kalibr or EuRoC `cam0` under `base_link` is such a frame. The rule also holds for a frame that
   hangs by a static link within 20° of no turn from a frame with optical axes. That neighbor has optical axes by its
   name or by such a static link, as Kalibr's `cam1` under `cam0` does.
3. "default": neither rule applies, so the frame has body axes.

The second rule takes one step only, and on static links only. The values of a moving link, such as `odom` to
`base_link`, say nothing about a mount. The 20° tolerance lets a tilted camera pass. Every other turn between the two
axis conventions lies 90° or more from that rotation. The docstring names one known limit: a sibling sensor mounted at
exactly `R_OPT_LINK` from the camera's parent still makes a body camera optical. An empty frame name gives no axes.

#### The extrinsic from TF

`lidar.extrinsic` returns the extrinsic record and one `T_cam_lidar` per frame. With a calibration, every frame takes
the calibration's matrix, and the function reads no TF. Without one, the function needs both frame names. It reads
the static edges and the `/tf` messages within all the frames' read windows, and it calls `camera_to_lidar` without a
time. Two cases make it read all of `/tf` instead, as the listing does:

- No path exists near the frames. The link can be on `/tf` only away from them.
- The camera and the LiDAR share one frame whose name does not give its axes. All of `/tf` then decides the axes.

When all of `/tf` gives a path, the function keeps only the edges of that chain's links.

The camera's axes are decided once, from those edges, and hold for every frame. For a static chain, every frame takes
the same matrix. For a dynamic chain, each frame takes the value nearest its camera stamp, from the `/tf` values logged
within its own read windows. The camera stamp is the header stamp when the camera's clock is "header", else the log
time. A TF publisher on another clock therefore cannot give a frame another frame's value. A frame whose windows hold
no value of the link takes the nearest value of all.

`link_gaps` measures, per frame, how far the used `/tf` value lies from the frame's stamp. When that gap exceeds 0.4 s (`READ_S`), the stage adds a warning. The warning starts with "TF links <a> to <b> on /tf, and <k> of the <n> frames have no /tf value of that link". The warning also gives the largest gap and advises the check images or the calibration.
Without a path, the stage fails with one of the `tf_reason` texts:

- "the camera's images have no frame_id, so the bag's TF cannot link them to <lidar>; upload the calibration".
- "the scans of <topic> have no frame_id, so the bag's TF cannot link them; upload the calibration".
- "the bag's TF does not link <camera frame> to <lidar frame>; upload the calibration".

The extrinsic record holds `source` ("tf" or "calibration"), `file`, `calibration_sha256`, `chain`, `link`,
`camera_axes`, `camera_axes_from` and `T_cam_lidar`. For TF, `T_cam_lidar` is the matrix of the first frame by name,
rounded to 6 decimals. The projection uses the unrounded matrices.

The listing makes the same decisions in advance. Each camera topic in `topics.json` gains `frame_id`, `camera_axes`,
`camera_axes_from` and `tf_links`. `tf_links` maps each LiDAR topic to "static", "dynamic" or null. The listing reads all of `/tf` in its one pass. The listing keeps the last value of a static link and the first value of a dynamic link.
`topics.json` "tf" lists each link once, with parent, child, static and `T_parent_child`.

### The calibration file

#### Upload and storage

A bag job can take a LiDAR-camera calibration file. Two server routes store and remove the file (see the chapter "The
web app server, the job runner and the command line"). `PUT /api/jobs/{id}/calibration?name=N&lidar_topic=L` takes the
file as the raw body. `DELETE /api/jobs/{id}/calibration` removes it.

| Rule of the upload | Answer |
|---|---|
| the name is missing or longer than 200 characters | 400 "name the file: ?name=<file name>" |
| the suffix is not `.yaml`, `.yml` or `.json` | 415 |
| over 64 KB (`MAX_CALIBRATION`), by Content-Length or while streaming | 413 |
| a Stray capture, a video job, or an upload in progress | 409 |
| a job in the status analyzing, queued or running | 409 |
| a job with LiDAR that waits for its part list | 409 |
| an empty body | 400 "the calibration file is empty" |
| L is given but is not a LiDAR topic of the bag | 400 with the reason of `jobs.lidar_topic_error` |
| `read_calibration` refuses the file | 400 with the reason, cut to 300 characters |

The server parses the file first. Then it repeats the job test and writes the file in one step under the runner's
lock. The file goes to `J/lidar/calibration/<safe name>` with mode 0600, in folders of mode 0700. The server deletes an
earlier calibration file first, so a job holds one calibration at a time. `job.json` "calibration" becomes `{name,
bytes, sha256, lidar_topic}` plus every field that `read_calibration` returned. The answer is `calibration_summary`:
`name`, `bytes`, `translation_m`, `rotation_deg`, `has_intrinsics`, `camera_axes`, `time_offset_s` and `lidar_topic`.

`lidar_topic` binds the file to one LiDAR topic. Start then refuses another LiDAR topic, and so does the stage. The reason reads "the calibration <name> is for <A>, not <B>; choose <A>, or upload a calibration for <B>". The stage does not test a
calibration with a null `lidar_topic`. A change of the camera topic deletes the calibration, because its `T_cam_lidar`
and K belong to the other camera.

The stage reads the stored file again (`lidar.calibration`). A missing file fails with "the calibration file <name> is
missing; upload it again". A parse error fails with "the calibration: <reason>". The stage hashes the file's bytes, and
the SHA-256 hash enters the cache key and the record.

#### Formats and keys

`lidar_scale.read_calibration(text, name)` reads JSON for a `.json` name and YAML for any other name. YAML goes
through ruamel.yaml's safe pure-Python loader, or PyYAML's safe loader when ruamel.yaml is missing. Without either, a
YAML file fails with "reading YAML needs ruamel.yaml or PyYAML; give the calibration as JSON". The reader removes a
byte order mark. Bytes that are not UTF-8 fail with "<name> is not a text file". The README gives this example, with
made-up numbers:

```yaml
T_cam_lidar:           # 4x4, meters: x_cam = T_cam_lidar x_lidar
  - [0.0, -1.0,  0.0,  0.05]
  - [0.0,  0.0, -1.0, -0.10]
  - [1.0,  0.0,  0.0, -0.02]
  - [0.0,  0.0,  0.0,  1.0]
camera_axes: optical   # or body (x forward, y left, z up)
time_offset_s: 0.0     # t_lidar = t_cam + time_offset_s
K: [600.0, 600.0, 320.0, 240.0]   # optional: fx, fy, cx, cy (or 3x3)
D: [0.1, -0.05, 0.0, 0.0, 0.0]    # optional, with distortion_model
distortion_model: plumb_bob
image_size: [640, 480]            # [width, height] that K is for
```

| Key | Meaning |
|---|---|
| `T_cam_lidar` | 4x4 in meters, x_cam = T x_lidar: a nested list, 16 numbers, or OpenCV's {rows, cols, data} |
| `T_lidar_cam` | the inverse, which the reader inverts |
| `Rcl`, `Pcl` | FAST-LIVO2's rotation (9 numbers) and translation (3), at the top level or under `extrin_calib` |
| `camera_axes` | "optical" (the default) or "body" |
| `time_offset_s` | the LiDAR clock minus the camera clock, in s. Absent or null means none, and 0 is a given offset |
| `K` or `camera_matrix` | a 3x3 matrix, 9 numbers, or fx, fy, cx, cy |
| `D` or `distortion_coefficients` | the distortion coefficients |
| `distortion_model` | plumb_bob, rational_polynomial or equidistant, or an alias |
| `image_size`, or `image_width` and `image_height` | the [width, height] that K is for |

A file must give exactly one of `T_cam_lidar`, `T_lidar_cam` and the pair `Rcl` and `Pcl`. Three other layouts work:

- A ROS 2 parameter file, one node with `ros__parameters`, is read from inside that node.
- ROS camera_info's `camera_matrix`, `distortion_coefficients`, `image_width` and `image_height` serve as K, D and the
  image size.
- An OpenCV FileStorage file, with a `%YAML` header and `!!opencv-matrix` tags, is read as YAML. Without a
  `distortion_model`, 4 or 5 coefficients then mean plumb_bob, and 8, 12 or 14 mean rational_polynomial. A `D` key
  never gets a guessed model.

The reader refuses Kalibr's `intrinsics` and `distortion_coeffs`, with a reason that names K and D instead.

#### Checks of the calibration

`read_calibration` refuses a file with a plain reason in these cases:

- The last row of the transform is not [0, 0, 0, 1].
- The rotation is not orthonormal: |R R^T − I| is 1e-3 (`ORTHONORMAL_TOL`) or more. A smaller error goes away by a
  singular value decomposition (SVD), R = U V^T.
- The rotation is a reflection (det R ≤ 0).
- The translation is longer than 2 m (`MAX_TRANSLATION`): "the translation is <d> m: is it in millimeters?".
- `camera_axes` is neither "optical" nor "body".
- K lacks positive fx, fy, cx and cy, or a last row of [0, 0, 1].
- D has nonzero coefficients without a model, a model comes without D, or the model is unknown.
- `image_size` is not two positive integers, or `time_offset_s` is not a number.
- The YAML uses anchors or aliases (& and *), or nests lists and maps deeper than 16 levels (`MAX_YAML_DEPTH`).

The last rule protects the parser. A few hundred bytes of nested aliases can stand for billions of numbers, and deep
brackets keep the pure-Python parser busy for minutes. `_plain_yaml` walks the parser's events and stops at the first
anchor or at depth 17, before the loader builds anything. A JSON file nested too deeply fails with "<name> nests lists
and maps too deeply".

The result is `{T_cam_lidar, camera_axes, time_offset_s, K, D, distortion_model, image_size, given_as}`. The result's
`T_cam_lidar` always maps LiDAR points to the camera's optical axes. For "body", the reader multiplies by `R_OPT_LINK`
on the left. `given_as` names the key that the file used.

#### How the calibration replaces TF

A calibration changes four things in the stage:

- The extrinsic comes from the file, with `source` "calibration" and `camera_axes_from` "calibration". The stage reads
  no TF.
- The calibration's K, D and model replace the camera_info's intrinsics, when the file gives K.
- `time_offset_s` adds a second read window and keeps the header base.
- The file's hash enters the cache key and `extrinsic.calibration_sha256`. An upload or a delete therefore makes both
  stale.

### The camera model

#### Where the intrinsics come from

`lidar.intrinsics` returns `{source, K, D, model, R, size, frame_size}`. The function tries the sources in this order:

1. Undistorted frames: the pinhole K of `frames/undistort.json`, with no distortion and no R.
2. The calibration's K, D and `distortion_model`. K is for `image_size`, or for the frames' size when the file gives
   none.
3. The first message of the camera topic's camera_info (`rosbag.camera_model`).

A calibration with D but without K gets a warning. The warning reads "the calibration has D but no K, so the camera_info's intrinsics are used and its D is not". Without any source, the stage fails with "<topic> has no usable camera_info (<info
topic>); give K (and D) in the calibration".

`fit_matrix` adapts K to the frames' size. When the sizes differ, the two scale factors must agree within 1%
(`ASPECT_TOL`). Otherwise the stage fails. The reason reads "the intrinsics (<source>) are for WxH images but the frames are WxH; give K for the frames' size in the calibration". `rosbag.rescale(K, sx, sy)` keeps pixel centers at integers: u' = (u
+ 0.5) sx − 0.5.

#### The camera_info rules

`rosbag.camera_model` reads the camera_info topic of the image topic's namespace (see the chapter "Inputs: video,
rosbag and Stray Scanner"). The function picks the matrix by these rules:

- A topic with a "rect" segment in its name uses the left 3x3 of P and no distortion. When P is unusable and D is all
  zero, it uses K.
- A raw topic with an all-zero D uses K and no distortion, or P when K is unusable.
- Any other raw topic uses K, D and the model that `lidar_scale.distortion` names. An unknown model raises "<info
  topic>: <reason>; use a rectified topic or give K and D in the calibration".
- A matrix is unusable when fx or fy is under 0.1 (`MIN_FOCAL`) times the camera_info's long side. A principal point outside that image, or a last row other than [0, 0, 1], also makes the matrix unusable.

The matrix follows the camera_info's region of interest (`roi`) and binning. A camera_info for another image size
with the same aspect ratio, within 1%, scales to the images. Another aspect ratio raises an error. A camera_info of size
0x0 counts as the images' size.

R turns points from the camera's TF frame into the frame that K projects. R is the camera_info's R, a stereo
rectification, when K comes from P, else the identity. A camera_info R that is not a rotation counts as the identity.

The stage applies R after `T_cam_lidar`. A `T_cam_lidar` from TF or from a calibration must therefore go to the unrectified optical frame. A calibration without K gets a warning on a topic whose R is not the identity. The warning starts with "the camera_info of <topic> has a rectification R of <a> deg". The warning also states this rule and says to give K in the calibration when the calibration used the rectified images.

#### Distortion models

`lidar_scale.distortion(D, model)` returns the canonical model name and the coefficients as floats. The function first
strips and lowers the name. The aliases radtan and radial-tangential mean plumb_bob. The aliases fisheye,
kannala_brandt and kannala-brandt mean equidistant. These rules apply to the coefficients:

- No model ("", "none", "pinhole" or null) is allowed only with an all-zero D.
- An unknown model fails with "unknown distortion model <m>; use plumb_bob, rational_polynomial or equidistant".
- equidistant takes 4 coefficients, k1 to k4. A nonzero term after the fourth fails.
- A nonzero term after the eighth fails, because the code does not support the thin prism and tilt terms after k6.

`distort(x, y, D, model)` maps normalized pinhole coordinates to distorted ones, as OpenCV and ROS do. The models plumb_bob and rational_polynomial take D = k1, k2, p1, p2, k3, k4, k5, k6, with missing terms at 0:

```
r2 = x^2 + y^2
radial = (1 + k1 r2 + k2 r2^2 + k3 r2^3) / (1 + k4 r2 + k5 r2^2 + k6 r2^3)
x_d = x radial + 2 p1 x y + p2 (r2 + 2 x^2)
y_d = y radial + p1 (r2 + 2 y^2) + 2 p2 x y
```

The equidistant model, the Kannala-Brandt model that OpenCV calls fisheye, works on the angle from the axis:

```
theta = atan(r),  with r = sqrt(x^2 + y^2)
theta_d = theta (1 + k1 theta^2 + k2 theta^4 + k3 theta^6 + k4 theta^8)
(x_d, y_d) = (x, y) theta_d / r
```

The pixel is then u = fx x_d + skew y_d + cx and v = fy y_d + cy.

#### The fold limit and the projection guards

Far outside the calibrated field, the distortion polynomial folds points back into the image. Such points land on
wrong pixels. `fold_limit(D, model, hi)` samples the distortion curve at 4,097 points (`FOLD_STEPS` intervals of
4,096) on [0, hi]. The function returns where the curve first stops increasing, or infinity. The curve is r times the
radial factor for plumb_bob and rational_polynomial, and theta_d for equidistant.

`lidar_scale.project(X_c, K, D, model, size)` turns camera points into pixels and returns `(u, v, z, ok)`. Three guards
come before the distortion:

- A point must be finite and lie more than 0.1 m (`MIN_Z`) in front of the camera.
- For plumb_bob and rational_polynomial, the undistorted pinhole pixel must lie inside the image grown by 20% (`FOLD_MARGIN`) of its size on every side. The radius must also lie below the fold limit, which the function
  searches up to the radius of the grown image's farthest corner.
- For equidistant, the angle from the axis must lie below the fold limit on [0°, 90°]. A pinhole bound would drop a wide
  fisheye's outer ring.

`ok` then marks the points whose distorted pixel lies inside the image. That test is −0.5 ≤ u < W − 0.5 and −0.5 ≤ v < H − 0.5.

`unproject(u, v, K, D, model, size)` inverts `project` and returns rays (x, y, 1). A fixed-point iteration moves x and
y by what `distort` still misses, divided by the distortion's gain there. The iteration runs at most 200 steps
(`UNPROJECT_STEPS`), because a wide fisheye's outer ring needs that many. A pixel is ok when `project` sends its ray
back within 0.01 px (`UNPROJECT_TOL_PX`). A pixel that does not converge, or that lies past the fold, is therefore not
ok. The DA3 surface of the Inputs tab uses `unproject`.

#### Undistorted frames

A bag job whose calibration gives K, D and a model can turn on undistortion (`job.json` "undistort"). Start refuses
"undistort" otherwise, with "undistort needs a rosbag job with a calibration that gives K, D and distortion_model".
The `extract` stage then remaps every pool frame to a pinhole image of the same size (see the chapter "Inputs: video, rosbag and Stray Scanner"). Three functions of `lidar_scale` do the work for `video.undistortion`:

- `pinhole_like(K, size)` gives the pinhole K: one focal length, the mean of fx and fy, and the principal point at
  ((W − 1)/2, (H − 1)/2). A wide fisheye loses its outer ring.
- `undistort_map(K, D, model, size, K_out, out_size)` gives, for each output pixel, its position in the distorted
  image as float32 maps `(us, vs)`. Each output pixel's pinhole ray goes through `project` with its guards. The maps
  hold NaN where the ray lands outside the distorted image or past the fold.
- `remap(img, us, vs)` samples the image bilinearly at the maps. The output is black where a map is NaN or outside the
  pixel centers.

`frames/undistort.json` holds `{version, K, size, source {K, D, model, size}, calibration_sha256, covered}`. `covered`
is the share of output pixels that the distorted frame fills. The `lidar` stage then projects with the record's
pinhole K and no distortion. The stage first tests the record (`lidar.undistorted`). The version must be 1
(`steps.UNDISTORT_VERSION`), and `calibration_sha256` must equal the job's calibration hash. Otherwise the stage fails
with "the frames were not undistorted with the job's calibration; build again from extract".

### Projection into each frame

The stage turns each frame's LiDAR points into samples in three steps:

1. `to_camera` applies the frame's `T_cam_lidar` and then the camera_info's R. The points then live in the frame where
   a sample's z lives.
2. `project` fits K to the frame's size (`fit_matrix`) and calls `lidar_scale.project`.
3. `to_samples` keeps the points with `ok`. It returns `[u, v, z]` and the camera points, row for row, as float32.

The stage also builds the frame's cloud `(xyz, scan)`. `xyz` holds the camera points of the samples. `scan` applies
`frame_points` to the subsets kept before the in-view filter, turns them into the camera frame and keeps the finite
ones. `at_most` then thins `scan` at random to at most 60,000 points (`SCAN_POINTS`), seeded by the frame number, in
order. A stride would draw stripes on an organized cloud. For a spinning LiDAR, `scan` is a full turn, also behind the
camera.

The stage records the LiDAR's origin in each frame, with the frame's size (`info.rays`). The origin is `to_camera` of
the point (0, 0, 0), rounded to 6 decimals. The estimator traces the LiDAR's rays from these origins.

### The samples cache

Reading a bag is slow, so the stage caches its result in `J/lidar/`:

| File | Content |
|---|---|
| `lidar/samples.npz` | one float32 (N, 3) array `[u, v, z]` per frame, named by the frame |
| `lidar/clouds.npz` | `<frame>_xyz`, the samples' camera points row for row, and `<frame>_scan`, both float32 (M, 3) |
| `lidar/samples.json` | `key`, `frames`, `clouds`, `info`, and `points` (the sample count per frame) |

`cache_write` deletes `samples.json` first, writes the two NPZ files through a temporary name, and writes
`samples.json` last. `cache_read` hits only when the stored key equals the new key and every pool view is in
"frames". A missing or unreadable `clouds.npz`, or a missing frame array, is a miss. On a hit, the stage prints "LiDAR
samples of <n> frames from the cache (lidar/samples.npz)" and reads no scans. The record's `source.cache` says "hit" or
"miss".

The bag's key holds these fields:

- `version` 8 (`CACHE_VERSIONS["rosbag"]`) and `kind` "rosbag".
- `input`: the bag's name, bytes and `mtime_ns`.
- `topics`: the camera topic and the LiDAR topic.
- `calibration_sha256`: the calibration's hash, or null.
- `window_ms`: [50, 100], the bounds of the point window.
- `undistorted_K`: the pinhole K, only for undistorted frames.

A rerun with the same key, for example after a mask change, reads no scans. Another bag file, another calibration or
another cache version is a miss.

## Stray Scanner source

A Stray Scanner capture is an iPhone export that the user zips (see the chapter "Inputs: video, rosbag and Stray
Scanner"). The export holds `rgb.mp4`, `depth/NNNNNN.png`, `confidence/NNNNNN.png`, `odometry.csv`,
`camera_matrix.csv` and `imu.csv`. The depth images hold z-depth in millimeters as 16-bit values, 256 x 192 px on a
phone, aligned with the color camera. The confidence images hold ARKit's confidence of each depth pixel: 0, 1 or 2.
Depth image NNNNNN belongs to frame NNNNNN of `rgb.mp4`. The scale of a capture therefore needs no extrinsic, no time
matching and no intrinsics.

### The steps of stray_samples

`lidar.stray_samples(J, job, spec, names)` runs these steps:

1. The function tests the input. The job's input must be a capture: "LiDAR of kind stray needs a Stray Scanner
   capture; this job's input is <kind>". The zip must be on the server: "the uploaded export <name> is not on the
   server; upload it again".
2. `frames/meta.json` "video" "kind" must be "stray": "frames/meta.json is not of a Stray Scanner capture; analyze the
   input again". The function reads k, the counterclockwise quarter turns that make the frames upright
   (`stray.turns`, from "rotation").
3. The function lists the frames (`frame_names`) and their sizes. A frame whose aspect ratio differs by more than 1% from the capture's upright frames fails. The reason reads "frames <names> are WxH, but the capture's upright frames are WxH; analyze the input again".
4. The function builds the cache key and returns the cached samples on a hit.
5. The function calls `stray.unpack`, which returns at once when `J/video/stray/.unpacked.json` matches the zip. A
   refused zip fails with the unpack's own reason. A disk error fails with "cannot unpack <name>: <error>".
6. The function looks for confidence images. Without any, it uses every depth pixel and warns: "the export has no
   confidence/ images, so every depth pixel is used, also the doubtful ones".
7. The function reads the intrinsics (`stray.intrinsics`). Without them it warns: "the export has no intrinsics (fx,
   fy, cx, cy in odometry.csv, or camera_matrix.csv), so the Inputs tab has no LiDAR points". The scale stays the same.
8. The function prints `PROGRESS 0.100` and "reading the depth images of <n> frames, turned <90 k> degrees". It reads
   each frame's depth image once (`stray.depth_points`), with `PROGRESS` lines up to 0.85.
9. The function warns about frames without samples, and fails when too few pool views remain.
10. The function writes the cache, unless a frame had an image that it could not use.

The key holds `version` 7 (`CACHE_VERSIONS["stray"]`), `kind` "stray", and `input`: the zip's name, bytes and
`mtime_ns`. The key also holds `turns` (k), `frame_sizes`, `min_confidence` 2 and `z_range_m` [0.1, 5.0].

### Frames without samples

A frame gets no samples, with a warning, in three cases:

- The frame has no depth image: "frames <names> have no depth image, so they have no samples".
- The export has confidence images, but the frame has none: "frames <names> have a depth image but no confidence
  image, so they have no samples".
- `depth_points` raises ValueError or OSError for the frame's images. The warning names the frames and the first
  error.

A warning names at most five frames, then "and <n> more". A damaged image costs only its own frame. The function then
skips the cache write, so the next run reads that frame again, in case a disk error passed. When damaged images leave fewer than 3 pool views (`lidar_scale.MIN_VIEWS`) with usable images, the stage fails. The reason reads "only <k> of the <n> views have depth and confidence images that can be used (at least 3 are needed); <first error>". Without confidence images, the
reason says "depth images".

### From a depth image to samples

`stray.depth_points(root, i, rgb_wh, k, K, min_conf=2, z_range=(0.1, 5.0))` reads frame i:

1. `_depth` reads the depth PNG, which must be a 16-bit image with one channel (Pillow modes `I;16`, `I;16B` or `I`). The
   function divides the values by 1,000 (`DEPTH_UNITS`) to get meters.
2. With `min_conf` above 0, `_depth` also reads the confidence PNG. That image must exist, must have one channel (`L`, `I;16`, `I;16B` or `I`) and must match the depth image's size.
3. The function keeps the pixels with z from 0.1 m to 5 m (`Z_RANGE`) and a confidence of at least 2 (`MIN_CONF`,
   ARKit's high confidence).
4. Each kept depth pixel (u_d, v_d) moves to the stored frame of size W x H: `u_s = (u_d + 0.5) * W / w_d - 0.5`, and
   the same for v. The function does not resample the depth itself.
5. `lidar_scale.rot90_points` turns the pixel by k counterclockwise quarter turns into the upright frame. Each turn
   maps (u, v) to (v, W − 1 − u) and swaps the width and the height.

`_pixels` refuses an image of more than 2^20 px (`MAX_DEPTH_PIXELS`) before decoding it: "<file> is WxH, larger than a
phone's depth images". A file that Pillow cannot decode raises ValueError with the file's relative name, never its path
on the server.

With K, the function also returns camera points for the Inputs tab and for the measured returns. A stored pixel with
depth z becomes `((u_s - cx) * z / fx, (v_s - cy) * z / fy, z)`. Each counterclockwise quarter turn then maps (x, y) to
(y, −x), as `rot90_points` maps the pixels. `xyz` holds the samples' points, row for row. `scan` holds every depth pixel
with z > 0, at any confidence and any range: 49,152 points on a phone.

`stray.intrinsics` takes each frame's K from the fx, fy, cx and cy columns of `odometry.csv`. Without those columns,
it takes `camera_matrix.csv`, the last frame's K, for every frame. That file must have at most 4,096 bytes (`MAX_CAMERA_MATRIX`) and three rows of three finite numbers. The last row must be 0 0 1, and fx and fy must be positive. The stage
scales K from the video's stored size to the frame's size with `rosbag.rescale`. Only the camera points use K, never
the scale.

The odometry timestamps give each frame's acquisition record: `frame`, `t_s` and, with a timestamp, `window_ns` [t, t].
A missing or unreadable `odometry.csv` leaves `t_s` null. The Stray info holds these fields:

- `source`: `{kind, file, depth_size, frames}`, where `frames` counts the sampled frames.
- `extrinsic`: `{source: "stray (depth aligned with the color camera)", calibration_sha256: null}`.
- `intrinsics`: `{source: "stray: depth scaled to the frame size", depth_size, frame_size, turns, min_confidence,
  z_range_m, K_from}`. `min_confidence` is 0 without confidence images. `K_from` is "odometry.csv",
  "camera_matrix.csv" or null.
- `time`: `{base: "frame index"}`.

## The estimator

`lidar_scale.estimate(pool_dir, samples, check_dir, points_out, source, rays, **overrides)` computes the scale on the
pool after `prep` and `da3`. The stage passes the pool views' samples, `J/lidar/check` as `check_dir`, its source kind,
and for a bag the rays. `overrides` change thresholds by name (`thresholds()`), and an unknown name raises TypeError.
The stage passes no overrides, so the module constants apply.

### Inputs and the loop over views

The estimator reads `pool/prep.json` for each view's crop box. It reads `depth`, `conf`, `image_files` and
`process_res` from `pool/da3_output.npz`. It loops over the pool views in natural order and skips a view that DA3 did
not process. A view missing from `prep.json` raises "<name> is not in <path>; rerun prep", and the stage writes that
reason. Each view uses its mask `pool/masks/<name>.png`, its crop, and DA3's depth and confidence arrays of h x w.

`view_ratio` first runs on every view without rays. For a bag, a view with a scale from that pass then goes on along the rays (`follow_rays`). The new record replaces the first one. A bag view without a first scale gets `passes` 0.
`points_out` receives each view's points with its DA3 depth and crop, so the stage does not read them again.

### Map to the DA3 grid

`source_to_grid` maps each sample through prep's crop box (x0, y0, x1, y1) to DA3's grid of w x h. The mapping uses
the half-pixel convention of `mvsam3d.cameras()`:

```
gu = (u + 0.5 - x0) * w / (x1 - x0) - 0.5
gv = (v + 0.5 - y0) * h / (y1 - y0) - 0.5
```

`grid_to_source` inverts the mapping. `pixel()` rounds half up to the nearest integer. The estimator drops samples that
are not finite, that have z ≤ 0, or that land outside the grid.

### The z-buffer

A LiDAR beside the camera sees surfaces that the camera cannot see, and their points land among the foreground's.
`zbuffer` compares each point with the smallest LiDAR z in its 3 x 3 neighborhood on DA3's grid. The function keeps the point when its z is at most 1.03 times that value, plus 9 cm:

```
keep = z <= (1 + ZBUFFER_TOL) * z_min_3x3 + ZBUFFER_ABS     # 0.03 and 0.09 m
```

The 9 cm term is three standard deviations of a spinning LiDAR's range noise. With the 3% alone, the nearest noisy
point of each window decided, and the kept points lay nearer than the surface. The README gives a synthetic example: a 128-row LiDAR with 3 cm of noise. The 3% rule alone gave a scale 1.0% low at 1 m and 4.0% low at 0.4 m. With the 9 cm term and the trim below,
the scale is 0.02% to 0.13% low.

### Mask erosion and confidence

The estimator resizes the pool mask to DA3's grid by nearest neighbor. The erosion starts at 1% (`ERODE_FRAC`) of the
grid's diagonal, rounded, and at least 1 px. The erosion shrinks by 1 px at a time, down to 0 px, while the eroded mask
keeps under 30% (`ERODE_KEEP`) of the mask's pixels. For example, a 504 x 378 grid has a diagonal of 630 px, so the
erosion starts at 6 px. The record stores the erosion as `erode_px`.

A point is valid when it lies in the eroded mask and DA3's depth there is finite and positive. DA3's `conf` at the
point must also be finite and at least the 30th percentile (`CONF_PERCENTILE`) of `conf` inside the whole mask. The
percentile uses the whole mask, not the eroded one. The record stores that threshold as `conf_min`.

### Ratio, trim and status

Each valid point gives r, its z divided by DA3's depth at its pixel. `trim` keeps the points whose ln r lies within
max(3 × 1.4826 × MAD, ln 1.02) of the median ln r. MAD is the median absolute deviation of ln r. The kept points are
the used points. At least half of the points stay, because half of them lie within one MAD. The view's scale s_i is
the median r of the used points, and `iqr_rel` is their interquartile range (IQR) divided by s_i.

The trim removes hidden points that the z-buffer misses. A sparse LiDAR such as a Mid-360 often has no foreground point
next to a hidden one. The README reports that such points moved s up by 1.2% to 2.3% at 0.4 m, with a 10 to 15 cm
baseline (synthetic). With the trim, hidden points far behind the object move s by at most 0.16%. The estimator tests
these statuses in order:

| Status | Condition |
|---|---|
| `no_mask` | the mask is empty |
| `no_samples` | no finite sample with z > 0 |
| `scattered` | along the rays only: `rays_mask` ≥ 30 and `front_rel` > 0.1 |
| `few_points` | under 30 valid points (`MIN_POINTS`), counted before the trim |
| `scattered` | `iqr_rel` > 0.25, or the trim drops over 40% of the valid points, or over 10% below their median r |
| `candidate` | any other view, which the combination makes `used` or `outlier` |

`few_points` counts before the trim, so the trim cannot turn a scattered view into one that the combination ignores. A
trim of over 40% (`MAX_TRIM_REL`) means two groups of about the same size, and the median could lie in either. Hidden
points always lie farther than the surface. A trim of over 10% (`MAX_TRIM_NEAR_REL`) below the median therefore shows
a problem that no occlusion explains. Up to 40% on the far side, the view keeps its scale.

The view's record counts the points at each step. `points` counts the finite samples with z > 0, `points_grid` those on
the grid, and `points_visible` those after the z-buffer. `points_mask` counts the points in the eroded mask, then come
`points_valid` and `points_used`. The record also gives `erode_px`, `conf_min` (4 decimals), `s` (6 decimals),
`iqr_rel` (4 decimals) and `status`. `view_ratio` also returns the visible points: `u` and `v` (source pixels), `r` (NaN
without valid depth), `used`, and `index`, each point's row in the samples.

### The LiDAR's rays (bag only)

A LiDAR beside the camera measures range along its own rays. The README names two effects that move s up at close
range:

- Range noise moves a point's pixel along the epipolar line by about f × noise × b over z^2, for a baseline b. That is
  about 11 DA3 px at 0.4 m. The z-buffer, the mask and DA3's depth are then read at the wrong pixel.
- The LiDAR sees faces of the object that the camera cannot see. Those points lie 0 to 15 cm behind the visible face,
  so the z-buffer and the trim keep them.

For a bag, the stage therefore passes rays to the estimator (`lidar.rays`). Each frame's ray record holds the camera points, the `xyz` of `clouds.npz`, row for row with the samples. The record also holds the LiDAR's origin in the camera frame. The camera that made the samples' pixels completes the record: K fitted to the frame, D, the model and the size. A Stray capture
has no rays, because its depth comes from the color camera's viewpoint.

#### Tracing one ray

`ray_hits(points, origin, camera, crop, depth, s)` finds where each ray meets s times DA3's depth, the surface as the
camera sees it. A ray runs from the origin through its point, at the measured range rho. The function samples the ray
where the true range can lie, from `rho / 1.25` to `rho / 0.75` (`RAY_SPAN` 0.25). The samples lie evenly in range. The
step count makes the span's pinhole length on the grid 0.5 DA3 px per step (`RAY_STEP_PX`), with 64 to 512 steps
(`RAY_STEPS`). Each ray has its own steps, so its result does not depend on the other rays traced with it.

The function traces the rays in chunks of at most 250,000 ray samples (`RAY_CHUNK`). At each sample, the gap g is the
sample's z minus s times DA3's depth there, read bilinearly. The gap is negative in front of the surface. It is
unknown outside the image, outside the grid and without valid depth. The ray meets the surface at its first sample
with g ≥ 0. Three cases give no hit:

- The depth changes there faster than on a surface seen 84° from face-on (`RAY_EDGE_DEG`), plus 0.5% of the depth
  (`RAY_EDGE_REL`). The ray then crossed an edge and came from behind the object as the camera sees it. Unknown depth
  also counts as an edge.
- The ray starts behind the surface.
- The ray meets no surface within its span.

A straight line fitted to the gap gives the crossing. The fit uses the samples within 3 DA3 px (`RAY_FIT_PX`) of the
first crossing, with no edge between them. The fit's zero gives the crossing's range, and its slope gives the change of
g along the ray. The fit needs at least 2 samples, a positive slope and a zero within the span. With noisy DA3 depth,
the first sample past the surface comes early, and the fit corrects that. A ray also counts as `front` when it stays in
front of the surface over its whole span, with at least one known sample.

#### The view along the rays

`view_ratio` with rays replaces the z-buffer by `ray_hits`, so a visible point must be a hit. The function reads the
mask, `conf` and DA3's depth where the ray meets the surface, not at the point's own noisy pixel. The ratio is the scale
that puts the crossing at the measured range:

```
r = s_ref + (range - range_at_crossing) * slope / depth_at_crossing
```

r is linear in the range noise, so the trim works on r itself, not on ln r. The trim keeps r within max(3 × 1.4826 ×
MAD, 0.02 × the median r) of the median. Without a baseline, with the origin at the camera, r equals z over DA3's depth
at the point, as in the pass without rays.

The twin rule keeps a hit only when its twin also lands in the image and on DA3's grid. The twin is the point mirrored
about its crossing along its ray. The samples hold only the points whose noisy pixel lies in the image. Near the
image's edge on the LiDAR's side, the points measured short are therefore gone, and the remaining points made s high.
The README reports that s was 0.35% to 0.71% high before this rule, and within 0.03% after it (synthetic).

The free-space rule uses `front_rel`, the share of rays that stay in front of the surface over their whole span. The
share counts only the points whose own pixel lies in the eroded mask and that the z-buffer keeps. The record gives that number of rays as `rays_mask`.

No occlusion explains a point in front of the surface. A view with `front_rel` over 0.1
(`RAY_MAX_FRONT`) is `scattered`, because its scale is likely the scale of another surface. An example is a wall close
behind a small object. This rule comes before `few_points` when `rays_mask` is at least 30, because a locked view has
few hits.

The ray record adds `points_hidden` (points on the grid that are not hits), `points_twin` (hits that the twin rule
drops), `rays_mask` and `front_rel` (4 decimals). `points_visible` then counts the hits whose twins land on the grid.
Therefore `points_grid` equals `points_visible` + `points_hidden` + `points_twin`.

#### Passes

The crossings move with s, so `follow_rays` traces the rays more than once. Each pass starts from the s_i of the pass
before, and the first pass starts from the s_i without rays. The passes stop when s_i changes by less than 0.01%
(`RAY_TOL`), when s_i becomes None, or after 3 passes (`RAY_PASSES`). The record gives `passes`. The README reports that a second pass moves s_i by up to 0.17%, and a third by up to 0.07% (synthetic).

The README's synthetic near case has a 15 cm baseline and 3 cm of noise at 0.4 m. There, s is 0.78% high without rays and 0.03% high with them.

### Combination

`combine(views)` turns the per-view scales into one scale. Each candidate enters with x_i = ln s_i and a weight of
sqrt(min(`points_used`, 2000)) (`WEIGHT_CAP`). No weight exceeds the median weight. Without that cap, one dense view
could hold more than half the weight. That view would then be the median alone, its MAD would be 0, and every other
view would become an outlier. The function runs these steps:

1. m is the weighted median of x_i, and MAD is the weighted median of |x_i − m|.
2. The cut is max(3 × 1.4826 × MAD, ln 1.05) (`OUTLIER_MADS`, `OUTLIER_MIN_REL`).
3. A candidate beyond the cut becomes `outlier`, and the others become `used`.
4. s is e raised to the weighted median of the used views' x_i.
5. `spread_rel` is exp(RMS) − 1, where RMS is the weighted root mean square (RMS) of the used views' x_i about ln s.

`weighted_median` returns the value where the cumulative weight of the sorted values reaches half the total. When the
cumulative weight reaches exactly half, within 1e-9 of the total, the function returns the mean of the two middle
values.

### Failure checks

The combination fails at the first failed check of the table. A view "with points" is a `candidate` or a `scattered`
view.

| Check | Fails when |
|---|---|
| coverage | fewer than 3 views (`MIN_VIEWS`) have points |
| agreement | the used views are fewer than max(3, half the views with points, rounded up) |
| spread | `spread_rel` is over 0.08 (`MAX_SPREAD_REL`) |
| range | s lies outside 0.5 to 2 (`S_MIN`, `S_MAX`), likely an inverted transform or wrong units |

The reason states the fact and then the likely causes of the source (`CAUSES`). The facts read as follows:

- Coverage: "LiDAR points cover the object in only <k> of <n> views (at least 3 are needed)".
- Agreement: "the per-view scales disagree: <k> of the <n> views with LiDAR points agree (<a> scattered, <b>
  outliers) and at least <need> must".
- Spread: "the per-view scales spread by <p>%, more than 8%".
- Range: "the LiDAR scale <s> is far from Depth Anything 3's metric estimate".

| Check | Causes named for a bag | Causes named for a Stray capture |
|---|---|---|
| coverage | the object outside the LiDAR's view, or a wrong time window or T_cam_lidar | low phone confidence on the object, a small or far object, or masks that miss it |
| agreement | wrong masks, a time offset or a wrong T_cam_lidar | wrong masks, or a shiny or dark object |
| spread | a time offset or wrong masks | wrong masks, or a shiny or dark object |
| range | T_cam_lidar given as T_lidar_cam, or the units | depth images that do not hold millimeters |

A failed check still gives a combined s when any view was a candidate. The record then has `ok` false and a non-null
`s`. The `select` stage never applies such a scale. The estimator also adds warnings:

- "LiDAR samples for frames that are not pool views: <names> (pool views are named like f00012)". When no sample's name
  is a pool view, a reason that says so replaces the coverage reason. The stage never meets this case, because it
  passes only the pool views' samples.
- "<name>: its scale <s_i> is <+p%> from the others; left out", for each outlier.
- "no LiDAR samples in <k> of <n> views: <names>".

### Check images

With `check_dir`, the estimator writes `lidar/check/<view>.jpg` for every view. The image is the prep image, dimmed to
55%, with a long side of 640 px (`CHECK_SIDE`) and a green mask outline of 2 px. The image colors each point with a
valid ratio by r over the reference s. Blue means that the LiDAR reads nearer than DA3's depth times s, white means
agreement, and red means farther. The colors saturate at r over s of 0.8 and 1.25 (`CHECK_RANGE`). Used points are 3 x
3 px dots, and the other points are 2 x 2 px.

The reference s is the combined s, else the view's own s. A view without either shows its points in white. The JPEG
keeps full color resolution (quality 90, no chroma subsampling), because subsampling would wash the dots into the
background. The images help to spot calibration and timing errors.

### Constants of the estimator

| Name | Value | Meaning |
|---|---|---|
| `ZBUFFER_TOL`, `ZBUFFER_ABS` | 0.03, 0.09 m | relative and absolute tolerance of the z-buffer |
| `ERODE_FRAC`, `ERODE_KEEP` | 0.01, 0.3 | erosion as a share of the diagonal, smallest kept share of the mask |
| `CONF_PERCENTILE` | 30 | the DA3 conf percentile inside the mask |
| `MIN_POINTS` | 30 | fewer valid points give `few_points` |
| `MAX_IQR_REL` | 0.25 | a wider IQR over s_i gives `scattered` |
| `TRIM_MADS`, `TRIM_MIN_REL` | 3.0, 0.02 | width of the trim |
| `MAX_TRIM_REL`, `MAX_TRIM_NEAR_REL` | 0.4, 0.1 | largest trimmed shares before `scattered` |
| `RAY_SPAN` | 0.25 | the ray's span, ±25% of the measured range |
| `RAY_STEP_PX`, `RAY_STEPS` | 0.5 px, 64 to 512 | ray sampling |
| `RAY_EDGE_DEG`, `RAY_EDGE_REL` | 84°, 0.005 | the edge test |
| `RAY_FIT_PX` | 3 px | width of the crossing's fit |
| `RAY_MAX_FRONT` | 0.1 | a larger `front_rel` gives `scattered` |
| `RAY_PASSES`, `RAY_TOL` | 3, 1e-4 | passes along the rays |
| `RAY_CHUNK` | 250,000 | ray samples per chunk |
| `WEIGHT_CAP` | 2000 | the points that a weight counts at most |
| `OUTLIER_MADS`, `OUTLIER_MIN_REL` | 3.0, 0.05 | the outlier cut |
| `MIN_VIEWS` | 3 | minimum for coverage and agreement |
| `MAX_SPREAD_REL` | 0.08 | largest spread |
| `S_MIN`, `S_MAX` | 0.5, 2.0 | accepted range of s |
| `MIN_Z` | 0.1 m | nearest projected point |
| `CHECK_SIDE`, `CHECK_RANGE` | 640 px, 1.25 | check images |

## Outputs

### pool/lidar.json

`lidar.record` builds `pool/lidar.json` from the estimate and the source's info, and the stage writes the file last.

| Key | Content |
|---|---|
| `version` | `VERSIONS[kind]`: 3 for a bag, 2 for a Stray capture |
| `ok`, `s`, `reason` | the result, with a null `reason` when ok |
| `source` | bag: kind, file, camera_topic, topic, type, frame_id, scans, cache. Stray: kind, file, depth_size, frames, cache |
| `extrinsic` | bag: source, file, calibration_sha256, chain, link, camera_axes, camera_axes_from, T_cam_lidar. Stray: source, calibration_sha256 |
| `intrinsics` | bag: source, K, D, model, R, size, frame_size. Stray: the fields of the Stray info |
| `time` | bag: base, window_ms, offset_ms, log_minus_header_ms, log_minus_last_point_ms, scan_period_ms, scan_period_from, point_times. Stray: base |
| `views` | one record per view, with `name` and `frame`, the frame number |
| `combine` | the view counts, `spread_rel`, `mad_rel`, `cut_rel` and `thresholds` |
| `da3` | `process_res` and `grid` [w, h] |
| `warnings`, `seconds` | the source's warnings, then the estimate's, and the stage's time in s |
| `geometry` | the measured returns' index and its hash, or null |

`combine` holds `views`, `views_with_points`, `candidates`, `views_used`, `outliers`, `scattered`, `few_points`,
`no_mask` and `no_samples`. `candidates` counts the candidates before the cut. `mad_rel` and `cut_rel` are e^x − 1 of
the MAD and of the cut, with 5 decimals. `thresholds` lists all 25 thresholds by name. The record's `version` comes
from the job's kind, not from the estimate. The estimate gives 3 with rays and 2 without, and the stage always passes
rays for a bag, so the two agree.

When the samples cannot be made, the record has `ok` false, the reason, `views` [] and `combine` null. The record keeps
the source info known so far. It has no check images, no clouds, no `da3` and no `geometry`.

### The clouds for the Inputs tab

The Inputs tab shows each view's LiDAR points in 3D (see the chapter "The browser interface and the demo gallery"). The
stage writes `lidar/cloud/<view>.glb` for each pool view with points. A GLB file is the binary form of the GL
Transmission Format (glTF). `cloud_glb` writes the file by hand with struct and json, so `envs/web` needs no trimesh.
The file has one node per point set that has points, each a mesh with one POINTS primitive (mode 0):

| Node | Content |
|---|---|
| `scan` | the view's whole scan, at most 60,000 points |
| `used` | the camera points that the scale used |
| `diff` | the points with a finite ratio, also outside the mask, with a float attribute `_DIFF` and node extras |
| `da3` | DA3's surface at the reference s, only beside `diff`, and only for a bag |

`cloud_glb` turns each point into (x, −y, −z), glTF's axes: x right, y up, z toward the viewer. The camera sits at the
origin and looks down −z, as a glTF camera does. Each POSITION accessor has min and max, as glTF requires. The function
leaves out points that are not finite, and `diff` rows whose value is not finite. The stage writes no file for a view
without any point set.

`references` picks each view's reference s: the job's combined s when it exists, also on a failed record, else the
view's own. `view_diff` gives `_DIFF` as `z * (1 - s / r)` in meters, signed. Without a baseline, this value equals z
minus s times DA3's depth, positive when the LiDAR reads farther. The extras hold `s`, `median_m` (the median over the
used points, or null) and `used` (their count).

`da3_surface` samples DA3's depth at a fixed stride, at most 60,000 pixels (`DA3_POINTS`). Each pixel goes through the
crop to the source frame, then along its ray (`unproject`) to s times its depth. The function leaves out a pixel that
the camera model cannot invert. A Stray capture has no `da3` node, because its K stays inside `stray_samples`.

The stage writes each file under a temporary name and renames it. `select` copies the picks' files to
`run/lidar/<i>.glb` when it applies the scale, so a build with LiDAR off has none. The server serves
`run/lidar/<i>.glb`. The server serves `lidar/cloud/<view>.glb` only while `pool/lidar.json` says `ok` false
(`server.pool_clouds`, `server.resolve`). The Inputs tab then shows each pool view's points by frame name, to help find
a calibration error.

### Other effects of the record

`results.zip` holds `pool/lidar.json` as `lidar.json`. `GET /api/jobs/{id}` adds `lidar_current`, which is
`steps.done("lidar")` once the stage is done, else null. The response also adds `lidar_stale`: "calibration" when the
calibration's hash differs, else "estimator". `GET /api/jobs/{id}/selection` adds `lidar`, the record in short
(`lidar_compact`). That short form holds `ok`, `s`, `reason`, the counts, `spread_rel`, the source and the extrinsic's
source. It also holds `calibration_changed`, `estimator_changed`, the warnings, each view's name, s, `points_used` and
status, and `check_dir`.

## Measured returns kept for the agent

The `lidar` stage supervises the metric scale only. The agent stage uses the same returns for local shape (see the
chapter "Host checks, the judge and LiDAR geometry"). `lidar.write_geometry` keeps those returns per pool view after
the estimate.

### The pool files

`write_geometry` removes `J/lidar/geometry/` and creates the folder again with mode 0700. For each pool view with
camera points, the function writes `J/lidar/geometry/<view>.npz` under a temporary name:

| Array | Content |
|---|---|
| `xyz` | the measured endpoints in camera meters, row for row with the samples (float64) |
| `origin` | the sensor in camera meters: the bag's LiDAR origin in the frame, or 0 for Stray |
| `pixel` | each return's pixel in the prepared image, through prep's crop (`source_to_grid`) |
| `row` | the samples' row numbers, int64 |
| `flags` | uint16 bit flags |

The endpoints are the measurements, also where DA3 disagrees. The scale's trimmed rows and the viewer's differences
with DA3 play no part. A bag's `xyz` lies in the same rectified optical frame as the samples. A Stray capture's `xyz`
holds the upright, confidence-filtered points.

| Flag | Bit | Set when |
|---|---|---|
| `IN_MASK` | 1 | the return's prepared pixel lies in the mask |
| `BOUNDARY` | 2 | the return lies within 1% of the prepared image's diagonal (at least 1 px) of the mask's edge |
| `MIXED` | 4 | a nearer return in its 3 x 3 neighborhood of 2 px cells lies more than 3% plus 9 cm nearer |
| `CONF_MISSING` | 8 | every return of a Stray capture without confidence images |
| `CONF_LOW` | 16 | never set by the stage |
| `EXCLUDED` | 32 | outside the prepared image, not finite, or nearer than 0.1 m |
| `OFFSET` | 64 | every return of a sensor beside the camera (origin more than 1e-6 m away) |
| `HIDDEN` | 128 | an offset sensor's return in the mask that the scale's visibility test dropped |

`IN_MASK`, `BOUNDARY`, `MIXED` and `HIDDEN` apply only to returns that are not `EXCLUDED`. The visibility test is the
z-buffer, or for a bag the ray pass, and the visible rows are the rows of `view_ratio`'s `index`. A mask alone cannot
show that an offset LiDAR hit the surface that the camera sees, so `HIDDEN` supports the agent's check.

After every NPZ file, `write_geometry` writes `J/lidar/geometry/index.json`:

| Key | Content |
|---|---|
| `version` | 1 (`GEOMETRY_VERSION`, equal to `harpor.agent.lidar_geometry.VERSION`) |
| `kind` | "rosbag" or "stray" |
| `profile` | "livox" for a bag whose topic, frame or type names Livox or CustomMsg, else null |
| `sensor` | topic, type and frame_id |
| `capture` | the input's name, bytes and `mtime_ns`, and the calibration's hash |
| `prep_sha256`, `crops` | the hash of `pool/prep.json`, and each view's crop |
| `views` | per view: status, mask hash and acquisition time, plus file, hash, returns, model, origin, confidence and counts when available |

A view's `model` is "lidar_ray" for a bag and "aligned_depth_camera" for Stray. `confidence` is "not_provided" for a
bag, and "measured" or "missing" for Stray. `counts` gives the numbers of returns with `in_mask`, `boundary`, `mixed`,
`excluded` and `hidden`. An unavailable view has one of these reasons:

- "the view has no samples, crop or mask".
- "no camera points for this view: the export has no intrinsics" for Stray, else "no camera points for this view".
- "<n> samples but <m> camera points".

`write_geometry` returns `{index: "lidar/geometry/index.json", sha256, views}`, where `views` counts the available
views. The stage stores that result in `pool/lidar.json` "geometry". `pool/lidar.json` comes last, so an interrupted
write leaves no reference. An OSError, ValueError or KeyError sets "geometry" to null, with the warning "the LiDAR
returns were not kept for the agent's geometry check: <error>". The scale stays valid in that case.

### The run files

`views.copy_geometry` runs inside `build_run` when `select` applies a scale. The function copies each pick's NPZ file
to `J/run/lidar/geometry/<i>.npz` in run order. Then it writes `J/run/lidar/geometry/index.json` with `version`,
`kind`, `profile`, `pool_index_sha256` (the pool index's hash), `metric_scale` (s) and `views`. Each run view holds the
pool entry plus `index` and `pool_name`, and an available view also `file` and `pool_file`.

A pick without an entry is unavailable with "no entry in the pool index". The NPZ values stay in LiDAR meters, without the scale. A job without a
pool index gets no run index, and its agent stage reports the geometry as unavailable.

### Upgrading an older job

`python -m harpor.webapp.lidar geometry --job J` keeps the returns of a job whose `lidar` stage ran before
`write_geometry` existed. The command requires LiDAR on, a record that parses, and `steps.done("lidar")`. Otherwise it
exits with "the job has no current LiDAR scale record; run the lidar stage instead".

The command makes the samples again, runs the estimate without check images, and calls `write_geometry`. The command keeps the record's s, because the run
used that s. "geometry" gains `upgraded`: `{s_kept, s_now}`. When `run/prep.json` exists, the command also calls
`copy_geometry` for the run's picks, with the run's `metric_scale`.

## Failures and what the user sees

### Before the stage runs

`jobs.lidar_settings` tests the LiDAR settings before any stage runs, and the server answers 400 with the reason.
Start runs the full test. `server.lidar_check` runs the test for Build, Retry and Select again, when the run includes
the `lidar` stage or the scale is stale. `submit_build` repeats the test under the runner's lock, without opening the
bag.

| Case | Reason |
|---|---|
| a video job asks for LiDAR | "LiDAR needs a rosbag or a Stray Scanner input; this job's input is a video, so turn LiDAR off" |
| a Stray job with another value | 'lidar is null or {"kind": "stray"} for a Stray Scanner capture' |
| a bag job with a malformed value | 'lidar is null or {"topic": T}, a LiDAR topic of the bag' |
| the export or the bag is missing | "the uploaded export <name> is not on the server; upload it again", or the same for the bag |
| an unusable topic | "the LiDAR topic T cannot be used: <why>", or "T is not a LiDAR topic of the bag; its LiDAR topics are ..." |
| no camera topic | "choose the bag's camera topic first" |
| a calibration for another LiDAR topic | "the calibration <name> is for A, not B; ..." |
| no TF link and no calibration | the `tf_reason` text, from the listing's `tf_links` |
| a calibration K for another aspect ratio | the `fit_matrix` text, tested when the file gives `image_size` |
| no intrinsics | "<cam> has no usable camera_info (<info>); give K (and D) in the calibration" |
| an unreadable camera_info | "cannot read the intrinsics of <cam>: ...", or the `camera_model` error |

Another browser tab can change the calibration between the test and the build. The runner then refuses with "the
calibration changed while the job was starting; press Start again". A resume refuses with "the calibration changed
while the run was starting; try again". `Runner.resume` also refuses to confirm a part list while the scale or the undistorted frames are stale. The reason reads "the LiDAR scale or the undistorted frames are not current ...; cancel the job, then retry".

### During the stage

| Failure | What happens |
|---|---|
| no LiDAR, no pool views or no DA3 output | exit 1 without a record, and the job error "lidar: exit 1: <line>" |
| the samples cannot be made (`Failed`) | a record with `ok` false and the reason, without views, check images or clouds |
| a pool inconsistent with `prep.json` | a record with `ok` false and the estimate's ValueError |
| a failed check | a record with `ok` false, with views, check images and clouds |
| the returns cannot be kept | a warning, `geometry` null, and an unchanged scale |
| a damaged Stray image | a warning, no samples for the frame, and no cache write |
| a scan or TF message that cannot be decoded | a printed warning, and the message is skipped |

With a record of `ok` false, the job fails with "lidar: LiDAR scale: <reason>". The review page shows the reason, the
counts, the warnings and the check images. The Inputs tab shows the pool views' clouds. The next Build, Retry or Select
again starts from `lidar`, because the stage is not done. A stale record also starts the next run from `lidar`, and the
job stops in review to show the new scale.

When the scale failed or is missing, `select` stops with the `views.metric_scale` reason before it removes anything.
The job then fails at `select` with that reason.

## Open issues

Note 9 of the README lists these open issues. The code confirms the parts that code can show.

- According to the README, no real bag with a LiDAR and no real Stray capture has run yet. All test data in `tests/`
  is synthetic.
- The fit of `place` limits the final size to a few percent, however exact the LiDAR scale is (phase 0).
- The rays take one LiDAR origin per frame (`info.rays`). A rig that moves during the point window shifts the origin
  of the earlier and later points. The README reports s up to 0.20% high on average with the origin 1 to 3 cm off.
- The README tests the rays only on synthetic scenes, where DA3's depth has the true shape. With 3% of noise in DA3's
  depth, s along the rays comes out 0.81% high, more than without rays.
- Rays that graze an object's outline stay in front of DA3's blended depth there. Correct views of thin objects, or
  with blurred DA3 edges, can pass the `front_rel` limit of 0.1 and become scattered.
- `front_rel` follows the object's share of the mask's rays. A dark object that returns 15% of its points or less can
  keep a lock on the wall behind it under 0.1.
- Two conditions together make the near rule scatter most views along the rays. The conditions are DA3 edges blurred over 8 px or more, and range noise of 1 cm or less. The trim on linear r is tight at low noise.
- The code has no motion compensation. `frame_points` uses the points as they are: those within the window of the
  stamp, or the whole nearest scan without point times.
- Without per-point times, the header base matches a frame to the scan with the nearest stamp. A driver can stamp a
  scan at its start or at its end, so the match can be up to half a period off.
- A Livox Mid-360 sees from −7° to 52° vertically, so a low object near the sensor can get no points. The stage then
  fails with the coverage reason.
- A camera frame with optical axes that neither its name nor its TF links show still needs the calibration. An example
  is a camera that looks backward. `camera_axes_from` gives such a frame body axes.

## Tests

| Test file | What it verifies |
|---|---|
| `tests/test_lidar_scale.py` | `apply_scale`, the grid mapping and pixel rounding, the z-buffer, erosion and conf, the trim and the statuses |
| `tests/test_lidar_scale.py` | the synthetic near-field scenes with and without rays, the twin and free-space rules, passes, chunk independence |
| `tests/test_lidar_scale.py` | combination weights, outliers and checks, the reasons per source, `project`, `unproject` and the fold guards |
| `tests/test_lidar_scale.py` | `read_calibration` formats, aliases, errors and YAML safety, `undistort_map` and `remap` |
| `tests/test_webapp_lidar.py` | the stage on synthetic bags: TF and calibration extrinsics, the record, dynamic TF, Livox windows, one shared frame |
| `tests/test_webapp_lidar.py` | the time base cases, slow LiDARs and the second read, bad point times, the samples cache, every failure reason |
| `tests/test_webapp_lidar.py` | the clouds and their GLB layout, the comparison nodes, Stray samples and failures, the measured returns, the `geometry` command, undistorted frames |
| `tests/test_webapp_rosbag.py` | the LiDAR and TF listing, both decoders, the type store, `tf_chain`, `camera_axes_from`, windowed reads, `camera_model` |
| `tests/test_webapp_stray.py` | depth pixels on their color pixels for each turn, the intrinsics fallback, missing, oversized and damaged depth images |
| `tests/lidar_fixture.py` | a known-geometry job folder with `pool/lidar.json` "geometry" and `run/lidar/geometry/`, for the LiDAR geometry tests |

The stand-in stages of `tests/fake_steps.py` run the real `lidar` stage. For a job with LiDAR, the stand-in `da3`
multiplies the depth, the point maps and the camera translations by 0.8 (`FAKE_DA3_SCALE`). The stage must then find
1.25. The fake `place` sizes the box in the run's DA3 units, so a scale that `select` did not apply shows as 0.8 times
the size.
